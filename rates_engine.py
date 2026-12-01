"""
Interest-rate risk engine for the integrated stress test.

Market side (REAL data, data/market/us_treasury_curve_daily.csv):
  * Nelson-Siegel-Svensson zero curve fitted to the 11 constant-maturity Treasury par yields
  * PCA of daily curve changes (level / slope / curvature) and a plausibility test of the scenario
  * Diebold-Li dynamic Nelson-Siegel: monthly factors, VAR(1), residual bootstrap -> Monte Carlo curves

Institution side (SYNTHETIC bank):
  * cash-flow balance sheet: Treasury ladders, agency MBS with a prepayment S-curve, floating and fixed
    loans, non-maturity deposits with level-dependent betas, lagged repricing and rate-driven outflows,
    wholesale funding, long-term debt, interest-rate swap hedges
  * NII projection by quarter (constant balance sheet, maturing assets reinvested at the curve of the day)
  * EVE on the zero curve, key-rate durations, Basel IRRBB six standard shocks (USD calibration)

Units: rates in decimals, time in years, balances in $bn.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

TENOR_COLS = {"DGS1MO": 1 / 12, "DGS3MO": 0.25, "DGS6MO": 0.5, "DGS1": 1.0, "DGS2": 2.0, "DGS3": 3.0, "DGS5": 5.0, "DGS7": 7.0, "DGS10": 10.0, "DGS20": 20.0, "DGS30": 30.0}
KEY_TENORS = np.array([0.25, 1, 2, 3, 5, 7, 10, 20, 30], float)
DL_LAMBDA = 0.0609 * 12  # Diebold-Li (2006) decay, per year: curvature loading peaks near 2.5 years
MORTGAGE_SPREAD = 0.0175  # primary mortgage rate over the 10-year Treasury
MBS_CURRENT_SPREAD = 0.0125  # current-coupon MBS yield over the 10-year Treasury
MBS_OAS = 0.0050  # option-adjusted spread used to discount MBS cash flows
IRRBB_USD = dict(parallel=0.02, short=0.03, long=0.015)  # Basel IRRBB standard shock sizes for USD


# =============================================================================
# 1. Curve: data and Nelson-Siegel-Svensson
# =============================================================================
def load_curve(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[0], index_col=0)
    return df[list(TENOR_COLS)] / 100.0


def nss_zero(t, p):
    """Continuously-compounded zero rate under Nelson-Siegel-Svensson parameters p=(b0,b1,b2,b3,tau1,tau2)."""
    t = np.maximum(np.asarray(t, float), 1e-6)
    x1, x2 = t / p[4], t / p[5]
    g1 = (1 - np.exp(-x1)) / x1
    g2 = (1 - np.exp(-x2)) / x2
    return p[0] + p[1] * g1 + p[2] * (g1 - np.exp(-x1)) + p[3] * (g2 - np.exp(-x2))


def par_from_zero(T, zero_fn):
    """Bond-equivalent par yield for maturity T: bills (T<1) as a single payment, notes with semiannual coupons."""
    T = float(T)
    if T < 1.0:
        D = np.exp(-zero_fn(T) * T)
        return 2 * (D ** (-1 / (2 * T)) - 1)
    ts = np.arange(0.5, T + 1e-9, 0.5)
    D = np.exp(-zero_fn(ts) * ts)
    return 2 * (1 - D[-1]) / D.sum()


def fit_nss(par: pd.Series):
    """Fit NSS so that model par yields match the observed CMT par yields (least squares, multi-start)."""
    T = np.array([TENOR_COLS[c] for c in par.index])
    y = par.values
    best = None
    for tau1, tau2 in [(1.0, 8.0), (2.0, 10.0), (0.5, 5.0), (3.0, 15.0)]:
        x0 = [y[-1], y[0] - y[-1], 0.0, 0.0, tau1, tau2]
        res = least_squares(lambda p: np.array([par_from_zero(t, lambda s: nss_zero(s, p)) for t in T]) - y, x0, bounds=([0, -0.2, -0.3, -0.3, 0.1, 3.0], [0.2, 0.2, 0.3, 0.3, 5.0, 30.0]))
        if best is None or res.cost < best.cost:
            best = res
    p = best.x
    fitted = np.array([par_from_zero(t, lambda s: nss_zero(s, p)) for t in T])
    return p, pd.Series(fitted, index=par.index), float(np.sqrt(np.mean((fitted - y) ** 2)) * 1e4)


class Curve:
    """Zero curve = NSS base + an optional shift function delta(t) (decimal), used for every PV in the engine."""

    def __init__(self, p, shift=None):
        self.p, self.shift = p, shift

    def zero(self, t):
        z = nss_zero(t, self.p)
        return z + (self.shift(np.asarray(t, float)) if self.shift is not None else 0.0)

    def df(self, t):
        t = np.asarray(t, float)
        return np.exp(-self.zero(t) * t)

    def par(self, T):
        return par_from_zero(T, self.zero)

    def shifted(self, fn):
        base = self.shift
        return Curve(self.p, (lambda t: fn(t) + base(t)) if base is not None else fn)


# Basel IRRBB shapes (BCBS d368): short S(t)=s*exp(-t/4), long L(t)=l*(1-exp(-t/4))
def irrbb_shift(kind: str, P=IRRBB_USD):
    s, l, par_ = P["short"], P["long"], P["parallel"]
    S = lambda t: np.exp(-np.asarray(t, float) / 4)
    L = lambda t: 1 - np.exp(-np.asarray(t, float) / 4)
    return {"Parallel up": lambda t: par_ + 0 * np.asarray(t, float), "Parallel down": lambda t: -par_ + 0 * np.asarray(t, float), "Steepener": lambda t: -0.65 * s * S(t) + 0.9 * l * L(t), "Flattener": lambda t: 0.8 * s * S(t) - 0.6 * l * L(t), "Short rates up": lambda t: s * S(t), "Short rates down": lambda t: -s * S(t)}[kind]


def scenario_shift_params(short_bp: float, long_bp: float):
    """Solve the Basel-shape amplitudes (s, l) so the shift hits short_bp at 3 months and long_bp at 10 years."""
    A = np.array([[np.exp(-0.25 / 4), 1 - np.exp(-0.25 / 4)], [np.exp(-10 / 4), 1 - np.exp(-10 / 4)]])
    s, l = np.linalg.solve(A, np.array([short_bp, long_bp]) / 1e4)
    return s, l


def shape_shift(s, l, ws=1.0, wl=1.0):
    return lambda t: ws * s * np.exp(-np.asarray(t, float) / 4) + wl * l * (1 - np.exp(-np.asarray(t, float) / 4))


# =============================================================================
# 2. PCA and Diebold-Li dynamics on real data
# =============================================================================
PCA_COLS = ["DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10", "DGS20", "DGS30"]


def curve_pca(curve: pd.DataFrame, start: str, horizon_days: int = 63):
    """PCA of daily changes (bp) since `start`; plausibility of quarterly moves in PC space."""
    c = curve.loc[start:, PCA_COLS].dropna()
    d = c.diff().dropna() * 1e4
    cov = np.cov(d.values.T)
    w, V = np.linalg.eigh(cov)
    o = np.argsort(w)[::-1]
    w, V = w[o], V[:, o]
    for k in range(3):  # sign convention: level up, slope steeper, curvature hump
        ref = [V[:, 0].sum(), V[-1, 1] - V[0, 1], V[4, 2] - 0.5 * (V[0, 2] + V[-1, 2])][k]
        if ref < 0:
            V[:, k] *= -1
    expl = w / w.sum()
    # overlapping quarterly changes over the long history (1990+ where all tenors except 20/30 exist)
    q = curve.loc["1990":, PCA_COLS].dropna()
    dq = (q.shift(-horizon_days) - q).dropna() * 1e4
    sq = dq.values @ V[:, :3]
    return dict(cols=PCA_COLS, tenors=np.array([TENOR_COLS[c] for c in PCA_COLS]), loadings=V[:, :3], explained=expl[:3], n_days=len(d), q_scores=sq, q_dates=dq.index, q_changes=dq)


def scenario_plausibility(pca, shift_bp: np.ndarray):
    """Mahalanobis distance of the scenario's curve move vs historical quarterly moves (first 3 PCs)."""
    sc = shift_bp @ pca["loadings"]
    S = np.cov(pca["q_scores"].T)
    Si = np.linalg.inv(S)
    d2_s = float(sc @ Si @ sc)
    d2_h = np.einsum("ij,jk,ik->i", pca["q_scores"], Si, pca["q_scores"])
    pct = float((d2_h < d2_s).mean())
    # nearest historical quarter in curve-change space
    dist = np.sqrt(((pca["q_changes"].values - shift_bp) ** 2).mean(axis=1))
    j = int(np.argmin(dist))
    return dict(scores=sc, mahal=np.sqrt(d2_s), pct=pct, analog_date=pca["q_dates"][j], analog_rmse_bp=float(dist[j]), analog_move=pca["q_changes"].iloc[j], level_sd=float(sc[0] / np.sqrt(S[0, 0])), slope_sd=float(sc[1] / np.sqrt(S[1, 1])))


def dl_loadings(t, lam=DL_LAMBDA):
    t = np.maximum(np.asarray(t, float), 1e-6)
    g = (1 - np.exp(-lam * t)) / (lam * t)
    return np.column_stack([np.ones_like(t), g, g - np.exp(-lam * t)])


def diebold_li(curve: pd.DataFrame, start="1990"):
    """Monthly Diebold-Li factors by cross-sectional OLS, then VAR(1) by OLS on the factors."""
    m = curve.loc[start:].resample("ME").last()
    rows = []
    for dt, r in m.iterrows():
        r = r.dropna()
        if len(r) < 6:
            continue
        X = dl_loadings([TENOR_COLS[c] for c in r.index])
        b, *_ = np.linalg.lstsq(X, r.values, rcond=None)
        rows.append((dt, *b))
    f = pd.DataFrame(rows, columns=["date", "level", "slope", "curv"]).set_index("date")
    Y, X = f.values[1:], np.column_stack([np.ones(len(f) - 1), f.values[:-1]])
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ B
    eig = np.abs(np.linalg.eigvals(B[1:].T))
    return dict(factors=f, c=B[0], Phi=B[1:].T, resid=resid, max_eig=float(eig.max()))


def dl_simulate(dl, n, months, rng, f0=None, stress_resid_scale=1.0):
    """Simulate factor paths by residual bootstrap (keeps fat tails and cross-factor dependence)."""
    f = np.tile(dl["factors"].values[-1] if f0 is None else f0, (n, 1))
    out = np.empty((n, months + 1, 3))
    out[:, 0] = f
    R = dl["resid"]
    for k in range(1, months + 1):
        e = R[rng.integers(0, len(R), n)] * stress_resid_scale
        f = dl["c"] + f @ dl["Phi"].T + e
        out[:, k] = f
    return out


def dl_yields(F, tenors):
    """Yields (n, steps, K) at the given tenors from factor paths F (n, steps, 3)."""
    return F @ dl_loadings(tenors).T


# =============================================================================
# 3. Balance-sheet instruments (synthetic bank)
# =============================================================================
def deposit_beta(r, b_lo, b_hi, mid=0.030, width=0.015):
    """Level-dependent deposit beta: low when rates are low, rising steeply through the 3-4% zone (as in 2022-23)."""
    return b_lo + (b_hi - b_lo) / (1 + np.exp(-(np.asarray(r) - mid) / width))


def cpr(incentive):
    """Annual prepayment rate from the refinancing incentive (WAC minus market mortgage rate):
    housing turnover that falls when borrowers are locked in, plus a refinancing S-curve."""
    I = np.asarray(incentive, float)
    return 0.02 + 0.05 * np.exp(np.minimum(I, 0) * 25) + 0.40 / (1 + np.exp(-(I - 0.01) / 0.003))


def mbs_cashflows(bal, wac, coupon, wam_m, mort_rate, months=360):
    """Monthly pass-through cash flows under a static CPR implied by the market mortgage rate."""
    n = min(wam_m, months)
    smm = 1 - (1 - cpr(wac - mort_rate)) ** (1 / 12)
    t = np.arange(1, n + 1) / 12
    cf = np.zeros(n)
    B = bal
    for k in range(n):
        rem = wam_m - k
        i_m = wac / 12
        pay = B * i_m / (1 - (1 + i_m) ** (-rem))
        sched = pay - B * i_m
        prep = (B - sched) * smm
        cf[k] = B * coupon / 12 + sched + prep
        B -= sched + prep
        if B <= 1e-9:
            break
    return t, cf


def default_bank(loan_drawn_bn: float, loan_spread: float, r0: float):
    """Synthetic banking book consistent with the balance sheet in integrated_stress_model.BANK."""
    A = [
        dict(name="Cash & reserves", grp="Cash & repo", kind="float", bal=12.0, spread=0.0, reset=0.0),
        dict(name="Reverse repo", grp="Cash & repo", kind="float", bal=15.0, spread=0.0005, reset=0.0),
        dict(name="AFS Treasuries", grp="AFS", kind="ladder", bal=7.6, coupon=0.0325, m_lo=1, m_hi=7, afs=True),
        dict(name="AFS agency MBS (2020-21)", grp="AFS", kind="mbs", bal=3.6, coupon=0.030, wac=0.0355, wam=300, afs=True),
        dict(name="AFS agency MBS (2024-26)", grp="AFS", kind="mbs", bal=2.4, coupon=0.055, wac=0.0610, wam=345, afs=True),
        dict(name="AFS corporates", grp="AFS", kind="ladder", bal=2.4, coupon=0.0475, m_lo=2, m_hi=8, afs=True, credit=True),
        dict(name="HTM agency MBS (2020-21)", grp="HTM", kind="mbs", bal=6.0, coupon=0.025, wac=0.0310, wam=290),
        dict(name="HTM Treasuries", grp="HTM", kind="ladder", bal=4.0, coupon=0.019, m_lo=5, m_hi=12),
        dict(name="Corporate loans, floating", grp="Loans", kind="float", bal=0.8 * loan_drawn_bn, spread=loan_spread, reset=0.25),
        dict(name="Corporate loans, fixed", grp="Loans", kind="ladder", bal=0.2 * loan_drawn_bn, coupon=0.062, m_lo=1, m_hi=5),
        dict(name="Cards and HELOCs", grp="Loans", kind="float", bal=2.4, spread=0.085, reset=0.0),
        dict(name="Residential mortgages", grp="Loans", kind="mbs", bal=5.6, coupon=0.0425, wac=0.0425, wam=320),
    ]
    L = [
        dict(name="Insured deposits", grp="Deposits", kind="deposit", bal=18.0, b_lo=0.05, b_hi=0.40, core=0.85, life=6.0, lag=0.35, gamma=0.8),
        dict(name="Uninsured & operational deposits", grp="Deposits", kind="deposit", bal=21.0, b_lo=0.25, b_hi=0.70, core=0.50, life=2.5, lag=0.55, gamma=2.5),
        dict(name="Short-term wholesale", grp="Wholesale", kind="float", bal=7.0, spread=0.0025, reset=0.25),
        dict(name="Repo funding", grp="Wholesale", kind="float", bal=17.0, spread=0.0005, reset=0.0),
        dict(name="Long-term debt", grp="Debt", kind="ladder", bal=13.0, coupon=0.046, m_lo=1, m_hi=10),
    ]
    for d in L:
        if d["kind"] == "deposit":
            d["rate0"] = float(deposit_beta(r0, d["b_lo"], d["b_hi"]) * r0)
    return A, L


# ---------------------------------------------------------------- PV / cash flows
def ladder_cf(bal, coupon, m_lo, m_hi, age_q=0):
    """Uniform ladder of quarterly maturity buckets between m_lo and m_hi years; quarterly coupons."""
    mats = np.arange(int(round(4 * m_lo)), int(round(4 * m_hi)) + 1) / 4
    per = bal / len(mats)
    t = np.arange(1, int(4 * m_hi) + 1) / 4
    cf = np.zeros_like(t)
    for m in mats:
        cf[t <= m + 1e-9] += per * coupon / 4
        cf[np.isclose(t, m)] += per
    t = t - age_q / 4
    keep = t > 1e-9
    return t[keep], cf[keep]


def instrument_pv(x, curve: Curve, r0: float, extra_spread=0.0, age_q=0, deposit_mode="dynamic"):
    k = x["kind"]
    if k == "float":
        tau = max(x["reset"], 1 / 365)
        return x["bal"] * (1 + (r0 + x["spread"]) * tau) * float(curve.df(tau))
    if k == "ladder":
        t, cf = ladder_cf(x["bal"], x["coupon"], x["m_lo"], x["m_hi"], age_q)
        return float((cf * curve.df(t) * np.exp(-extra_spread * t)).sum())
    if k == "mbs":
        mort = curve.par(10.0) + MORTGAGE_SPREAD
        t, cf = mbs_cashflows(x["bal"], x["wac"], x["coupon"], x["wam"] - 3 * age_q, mort)
        return float((cf * curve.df(t) * np.exp(-(MBS_OAS + extra_spread) * t)).sum())
    if k == "deposit":
        # core balance runs off exponentially; non-core is effectively overnight
        dr = curve.zero(0.25) - nss_zero(0.25, curve.p)  # front-end shift
        r = r0 + dr
        if deposit_mode == "static":
            rate, life = x["rate0"], x["life"]
        else:
            rate = float(deposit_beta(r, x["b_lo"], x["b_hi"]) * r)
            life = x["life"] / (1 + 1.5 * max(dr, 0) * 100 * 0.10)  # higher rates shorten behavioural life
        t = np.arange(1, 121) / 4
        core = x["bal"] * x["core"]
        surv = np.exp(-t / life)
        prev = np.concatenate([[1.0], surv[:-1]])
        cf = core * ((prev - surv) + prev * rate / 4)
        return float((cf * curve.df(t)).sum()) + x["bal"] * (1 - x["core"])
    raise ValueError(k)


def swap_pv(N, K, T, curve: Curve, payer=True, age_q=0):
    """PV of a fixed-for-floating swap (float leg at par at the next reset)."""
    t = np.arange(1, int(4 * T) + 1) / 4 - age_q / 4
    t = t[t > 1e-9]
    if len(t) == 0:
        return 0.0
    D = curve.df(t)
    v = N * (1 - D[-1]) - N * K / 4 * D.sum()
    return v if payer else -v


def book_eve(A, L, swaps, curve, r0, credit_spread=0.0, deposit_mode="dynamic", age_q=0, by="grp"):
    """EVE = PV(assets) - PV(liabilities) + PV(swaps), with a breakdown by group."""
    rows = []
    for x in A:
        es = credit_spread if x.get("credit") else 0.0
        rows.append((x[by], x["name"], instrument_pv(x, curve, r0, es, age_q, deposit_mode)))
    for x in L:
        rows.append((x[by], x["name"], -instrument_pv(x, curve, r0, 0.0, age_q, deposit_mode)))
    for s in swaps:
        rows.append((s["grp"], s["name"], swap_pv(s["N"], s["K"], s["T"], curve, s["payer"], age_q)))
    df = pd.DataFrame(rows, columns=["grp", "name", "pv"])
    return float(df["pv"].sum()), df


def size_afs_hedge(A, curve, r0, hedge_ratio, T=5.0):
    """Pay-fixed swap notional so that the swap DV01 offsets `hedge_ratio` of the AFS rate DV01."""
    bump = curve.shifted(lambda t: 1e-4 + 0 * np.asarray(t, float))
    afs = [x for x in A if x.get("afs")]
    dv_afs = sum(instrument_pv(x, curve, r0) - instrument_pv(x, bump, r0) for x in afs)
    K = (1 - float(curve.df(T))) / (curve.df(np.arange(1, int(4 * T) + 1) / 4).sum() / 4)
    dv_sw = swap_pv(1.0, K, T, bump) - swap_pv(1.0, K, T, curve)
    return hedge_ratio * dv_afs / dv_sw, K, dv_afs


def key_rate_durations(A, L, swaps, curve, r0, bump_bp=1.0):
    """ΔEVE ($mm) for a +1bp triangular bump at each key tenor, by balance-sheet group."""
    base = book_eve(A, L, swaps, curve, r0)[1].groupby("grp")["pv"].sum()
    out = {}
    for i, k in enumerate(KEY_TENORS):
        lo = KEY_TENORS[i - 1] if i > 0 else 0.0
        hi = KEY_TENORS[i + 1] if i < len(KEY_TENORS) - 1 else 50.0

        def tri(t, k=k, lo=lo, hi=hi):
            t = np.asarray(t, float)
            up = np.clip((t - lo) / (k - lo), 0, 1) if i > 0 else np.ones_like(t)
            dn = np.clip((hi - t) / (hi - k), 0, 1) if i < len(KEY_TENORS) - 1 else np.ones_like(t)
            return bump_bp * 1e-4 * np.where(t <= k, up, dn)

        bumped = book_eve(A, L, swaps, curve.shifted(tri), r0)[1].groupby("grp")["pv"].sum()
        out[k] = (bumped - base) * 1e3
    return pd.DataFrame(out)


def effective_duration_convexity(x, curve, r0, h=0.0025):
    up, dn = curve.shifted(lambda t: h + 0 * np.asarray(t, float)), curve.shifted(lambda t: -h + 0 * np.asarray(t, float))
    p0, pu, pd_ = (instrument_pv(x, c, r0) for c in (curve, up, dn))
    return (pd_ - pu) / (2 * p0 * h), (pu + pd_ - 2 * p0) / (p0 * h * h), p0


# =============================================================================
# 4. NII projection (vectorised over paths)
# =============================================================================
def _ladder_flow(x, n, Q, par_fn, add):
    """Coupon income of a ladder; buckets that mature are reinvested at the ladder's longest maturity
    at the par yield of that quarter plus `add`."""
    mats = np.arange(int(round(4 * x["m_lo"])), int(round(4 * x["m_hi"])) + 1).astype(float)
    bal = np.full((n, len(mats)), x["bal"] / len(mats))
    cpn = np.full((n, len(mats)), x["coupon"])
    out = np.zeros((n, Q))
    for q in range(1, Q + 1):
        out[:, q - 1] = (bal * cpn).sum(axis=1) / 4
        mats -= 1
        hit = mats <= 0
        if hit.any():
            cpn[:, hit] = (par_fn(q, x["m_hi"]) + add)[:, None]
            mats[hit] = 4 * x["m_hi"]
    return out


def project_nii(A, L, swaps, idx, par_fn, r0, Q):
    """Quarterly NII ($bn) for paths of the overnight index idx (n, Q+1) and a par-yield function
    par_fn(q, T) -> (n,) giving the par yield at tenor T at the end of quarter q. Constant balance sheet:
    maturing and prepaid assets are reinvested at that day's yield of the same instrument type."""
    n = idx.shape[0]
    nii = np.zeros((n, Q))
    detail = {}
    avg = lambda q: 0.5 * (idx[:, q - 1] + idx[:, q])
    # ---------------- assets
    for x in A:
        k = x["kind"]
        inc = np.zeros((n, Q))
        if k == "float":
            for q in range(1, Q + 1):
                r_eff = idx[:, q - 1] if x["reset"] >= 0.25 else avg(q)
                inc[:, q - 1] = x["bal"] * (r_eff + x["spread"]) / 4
        elif k == "ladder":
            add = (0.012 if x.get("credit") else 0.0) + (0.02 if x["grp"] == "Loans" else 0.0)
            inc = _ladder_flow(x, n, Q, par_fn, add)
        elif k == "mbs":
            B_old = np.full(n, x["bal"])
            B_new = np.zeros(n)
            y_new = np.zeros(n)
            for q in range(1, Q + 1):
                mort = par_fn(q - 1, 10.0) + MORTGAGE_SPREAD
                c = cpr(x["wac"] - mort)
                runoff = B_old * (1 - (1 - c) ** 0.25 + 0.006)  # prepayment + scheduled principal
                inc[:, q - 1] = (B_old * x["coupon"] + B_new * y_new) / 4
                newy = par_fn(q, 10.0) + (MBS_CURRENT_SPREAD if x["grp"] != "Loans" else MORTGAGE_SPREAD)
                y_new = np.where(B_new + runoff > 0, (B_new * y_new + runoff * newy) / np.maximum(B_new + runoff, 1e-12), newy)
                B_new = B_new + runoff
                B_old = B_old - runoff
        nii += inc
        detail[x["name"]] = inc
    # ---------------- liabilities
    for x in L:
        k = x["kind"]
        exp_ = np.zeros((n, Q))
        if k == "float":
            for q in range(1, Q + 1):
                r_eff = idx[:, q - 1] if x["reset"] >= 0.25 else avg(q)
                exp_[:, q - 1] = x["bal"] * (r_eff + x["spread"]) / 4
        elif k == "ladder":
            exp_ = _ladder_flow(x, n, Q, par_fn, 0.011)  # our credit spread on new issuance
        elif k == "deposit":
            d = np.full(n, x["rate0"])
            B = np.full(n, x["bal"])
            gap0 = r0 - x["rate0"]
            for q in range(1, Q + 1):
                r = idx[:, q]
                target = deposit_beta(r, x["b_lo"], x["b_hi"]) * r
                d = d + x["lag"] * (target - d)
                gap = r - d
                out = np.clip(x["gamma"] * np.maximum(gap - gap0, 0), 0, 0.25) * B  # migration to money funds
                B = B - out
                replaced = x["bal"] - B
                exp_[:, q - 1] = B * d / 4 + replaced * (r + 0.0030) / 4
            detail[x["name"] + " balance"] = B
        nii -= exp_
        detail[x["name"]] = -exp_
    # ---------------- swaps (receive floating, pay fixed for payers)
    for s in swaps:
        sw = np.zeros((n, Q))
        for q in range(1, Q + 1):
            if q / 4 <= s["T"] + 1e-9:
                flt = idx[:, q - 1]
                sw[:, q - 1] = s["N"] * ((flt - s["K"]) if s["payer"] else (s["K"] - flt)) / 4
        nii += sw
        detail[s["name"]] = sw
    return nii, detail


# =============================================================================
# 5. Driver
# =============================================================================
# persistence of the scenario's short (Basel "short") and long components by quarter q=0..9:
# the Fed hikes and holds, then cuts as the downturn bites; the term-premium shock fades slowly
PATH_SHORT = np.array([0, 1.00, 1.00, 1.00, 0.80, 0.40, 0.00, -0.40, -0.60, -0.80])
PATH_LONG = np.array([0, 1.00, 0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.40, 0.35])


def run_rates(curve_file: Path, r0: float, short_bp: float, long_bp: float, ig_bp: float, loan_drawn_bn: float, loan_spread: float, hedge_ratio: float, rng, n_mc: int = 4000, real_start: str = "2016-11-28", Q: int = 9):
    curve_df = load_curve(curve_file)
    full = curve_df.dropna()
    asof = full.index[-1]
    par0 = full.loc[asof]
    p, fitted, rmse_bp = fit_nss(par0)
    base = Curve(p)
    A, L = default_bank(loan_drawn_bn, loan_spread, r0)
    K_afs_hedge = None
    N_afs, K_afs, dv_afs = size_afs_hedge(A, base, r0, hedge_ratio)
    swaps = [dict(name="AFS pay-fixed hedge", grp="Swaps", N=N_afs, K=K_afs, T=5.0, payer=True), dict(name="Debt receive-fixed hedge", grp="Swaps", N=0.40 * 13.0, K=0.042, T=5.0, payer=False)]
    # ------------------------------------------------ scenario curve (Basel shapes fitted to 3m and 10y moves)
    s_amp, l_amp = scenario_shift_params(short_bp, long_bp)
    shift = shape_shift(s_amp, l_amp)
    scen = base.shifted(shift)
    shift_at = {T: float(shift(T)) * 1e4 for T in TENOR_COLS.values()}
    # ------------------------------------------------ EVE: scenario, standard shocks, static vs dynamic deposits
    eve0, by0 = book_eve(A, L, swaps, base, r0)
    eve_s, by_s = book_eve(A, L, swaps, scen, r0, credit_spread=ig_bp / 1e4)
    d_grp = by_s.groupby("grp")["pv"].sum() - by0.groupby("grp")["pv"].sum()
    eve_static0 = book_eve(A, L, swaps, base, r0, deposit_mode="static")[0]
    eve_static_s = book_eve(A, L, swaps, scen, r0, credit_spread=ig_bp / 1e4, deposit_mode="static")[0]
    shocks = {}
    for kind in ["Parallel up", "Parallel down", "Steepener", "Flattener", "Short rates up", "Short rates down"]:
        c_ = base.shifted(irrbb_shift(kind))
        e_ = book_eve(A, L, swaps, c_, r0)[0]
        shocks[kind] = dict(deve=e_ - eve0)
    # ------------------------------------------------ AFS / HTM revaluation
    afs = [x for x in A if x.get("afs")]
    htm = [x for x in A if x["grp"] == "HTM"]
    pv = lambda xs, c, cs=0.0: sum(instrument_pv(x, c, r0, cs if x.get("credit") else 0.0) for x in xs)
    afs_pv0, afs_pvs = pv(afs, base), pv(afs, scen, ig_bp / 1e4)
    hedge_d = swap_pv(N_afs, K_afs, 5.0, scen) - swap_pv(N_afs, K_afs, 5.0, base)
    afs_unhedged_loss = afs_pv0 - afs_pvs
    afs_loss = afs_unhedged_loss - hedge_d
    htm_book = sum(x["bal"] for x in htm)
    htm_pv0, htm_pvs = pv(htm, base), pv(htm, scen)
    afs_rate_only = pv(afs, base) - pv(afs, scen)  # no credit spread
    # ------------------------------------------------ key-rate durations, MBS convexity
    krd = key_rate_durations(A, L, swaps, base, r0)
    mbs_stats = []
    for x in [y for y in A if y["kind"] == "mbs"]:
        d0, c0, p0_ = effective_duration_convexity(x, base, r0)
        d1, c1, p1_ = effective_duration_convexity(x, scen, r0)
        mort = base.par(10) + MORTGAGE_SPREAD
        mbs_stats.append(dict(name=x["name"], price0=100 * p0_ / x["bal"], dur0=d0, conv0=c0, dur_s=d1, conv_s=c1, cpr0=float(cpr(x["wac"] - mort)), cpr_s=float(cpr(x["wac"] - mort - long_bp / 1e4))))
    mbs_df = pd.DataFrame(mbs_stats)
    # ------------------------------------------------ NII: baseline (curve unchanged) vs scenario path
    tenors_needed = sorted({x["m_hi"] for x in A + L if x["kind"] == "ladder"} | {10.0})
    base_par = {T: base.par(T) for T in tenors_needed}

    def det_paths(ws, wl):
        idx = np.array([[r0 + float(shape_shift(s_amp, l_amp, ws[q], wl[q])(1 / 12)) for q in range(Q + 1)]])
        par_cache = {(q, T): base_par[T] + float(shape_shift(s_amp, l_amp, ws[q], wl[q])(T)) for q in range(Q + 1) for T in tenors_needed}
        return idx, (lambda q, T: np.array([par_cache[(q, T)]]))

    zero_path = np.zeros(Q + 1)
    idx_b, par_b = det_paths(zero_path, zero_path)
    idx_s, par_s = det_paths(PATH_SHORT, PATH_LONG)
    nii_b, det_b = project_nii(A, L, swaps, idx_b, par_b, r0, Q)
    nii_s, det_s = project_nii(A, L, swaps, idx_s, par_s, r0, Q)
    # static-deposit counterfactual (beta and balances frozen) to isolate the deposit behaviour
    L_static = [dict(x, b_lo=x["rate0"] / r0, b_hi=x["rate0"] / r0, gamma=0.0) if x["kind"] == "deposit" else x for x in L]
    nii_s_static, _ = project_nii(A, L_static, swaps, idx_s, par_s, r0, Q)
    nii_b_static, _ = project_nii(A, L_static, swaps, idx_b, par_b, r0, Q)
    # 12-month NII under the six standard shocks (instantaneous, held flat)
    for kind in shocks:
        f = irrbb_shift(kind)
        idx_k = np.array([[r0] + [r0 + float(f(1 / 12))] * Q])
        pc = {T: base_par[T] + float(f(T)) for T in tenors_needed}
        nk, _ = project_nii(A, L, swaps, idx_k, lambda q, T, pc=pc: np.array([pc[T]]), r0, Q)
        shocks[kind]["dnii_12m"] = float(nk[0, :4].sum() - nii_b[0, :4].sum())
    # ------------------------------------------------ real-data dynamics: PCA and Diebold-Li Monte Carlo
    pca = curve_pca(curve_df, real_start)
    plaus = scenario_plausibility(pca, np.array([float(shift(T)) * 1e4 for T in pca["tenors"]]))
    dl = diebold_li(curve_df)
    F = dl_simulate(dl, n_mc, 12, rng)
    Y = dl_yields(F, np.array([1 / 12] + tenors_needed))  # (n, 13, K)
    dY = Y - Y[:, :1, :]
    idx_mc = r0 + dY[:, ::3, 0]  # overnight index moves with the 1m yield
    col = {T: j + 1 for j, T in enumerate(tenors_needed)}
    par_mc = lambda q, T: base_par[T] + dY[:, 3 * q, col[T]]
    nii_mc, _ = project_nii(A, L, swaps, idx_mc, par_mc, r0, 4)
    dnii_mc = nii_mc.sum(axis=1) - nii_b[0, :4].sum()
    # 3-month EVE-at-risk: full key-rate revaluation of each simulated curve change
    dK = dl_yields(F[:, [0, 3]], KEY_TENORS)
    dK = (dK[:, 1] - dK[:, 0]) * 1e4  # bp at key tenors
    deve_mc = dK @ krd.sum(axis=0).values / 1e3  # $bn (linear in key rates)
    deve_lin_scen = np.array([float(shift(T)) * 1e4 for T in KEY_TENORS]) @ krd.sum(axis=0).values / 1e3
    ten10 = dl_yields(F, np.array([10.0]))[:, :, 0]
    return dict(
        asof=asof,
        par0=par0,
        nss=p,
        nss_fit=fitted,
        nss_rmse_bp=rmse_bp,
        base=base,
        scen=scen,
        s_amp=s_amp,
        l_amp=l_amp,
        shift_at=shift_at,
        A=A,
        L=L,
        swaps=swaps,
        hedge_N=N_afs,
        hedge_K=K_afs,
        afs_dv01_mm=dv_afs * 1e3,
        eve0=eve0,
        eve_s=eve_s,
        deve=eve_s - eve0,
        deve_by_grp=d_grp,
        deve_static=eve_static_s - eve_static0,
        shocks=pd.DataFrame(shocks).T,
        afs_loss=afs_loss,
        afs_unhedged_loss=afs_unhedged_loss,
        afs_hedge_gain=hedge_d,
        afs_rate_only=afs_rate_only,
        htm_book=htm_book,
        htm_pv0=htm_pv0,
        htm_pvs=htm_pvs,
        krd=krd,
        mbs=mbs_df,
        nii_base=nii_b[0],
        nii_scen=nii_s[0],
        nii_scen_static=nii_s_static[0],
        nii_base_static=nii_b_static[0],
        nii_detail_s=det_s,
        nii_detail_b=det_b,
        idx_scen=idx_s[0],
        pca=pca,
        plaus=plaus,
        dl=dl,
        dnii_mc=dnii_mc,
        deve_mc=deve_mc,
        deve_lin_scen=deve_lin_scen,
        ten10_mc=ten10,
        F=F,
    )


def afs_path_loss(rt, ig_bp, Q=9):
    """After-hedge AFS fair-value loss vs the unchanged curve at each quarter-end along the scenario path,
    with positions aged (pull to par) and the credit-spread shock fading like the long-rate component."""
    afs = [x for x in rt["A"] if x.get("afs")]
    base, r0 = rt["base"], None
    out = np.zeros(Q + 1)
    for q in range(1, Q + 1):
        c_q = base.shifted(shape_shift(rt["s_amp"], rt["l_amp"], PATH_SHORT[q], PATH_LONG[q]))
        cs = ig_bp / 1e4 * PATH_LONG[q]
        v_b = sum(instrument_pv(x, base, 0.0, 0.0, q) for x in afs)
        v_s = sum(instrument_pv(x, c_q, 0.0, cs if x.get("credit") else 0.0, q) for x in afs)
        h_b = swap_pv(rt["hedge_N"], rt["hedge_K"], 5.0, base, True, q)
        h_s = swap_pv(rt["hedge_N"], rt["hedge_K"], 5.0, c_q, True, q)
        out[q] = (v_b - v_s) - (h_s - h_b)
    return out
