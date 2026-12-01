#!/usr/bin/env python3
"""
Integrated market and credit stress test: "AI Unwind meets the Bond Vigilantes".

One-quarter scenario from 27 Nov 2026: tech -35%, broad equities -18%, 10y Treasury +110bp,
IG +120bp, HY +450bp, dollar -6%, oil -20%, VIX +22. The Fed hikes again and Treasuries fall
with stocks instead of hedging them.

Data: market history is real US data (data/market: FRED, Federal Reserve H.15, Cboe, EIA).
The bank, its portfolios and its counterparties are synthetic.

What it covers: VaR and ES by several methods with backtests, scenario revaluation of the
trading book, transaction costs, counterparty exposure and CVA with wrong-way risk, Merton,
a CreditMetrics loan book, PD backtests, market/credit integration, interest-rate risk
(rates_engine.py), capital and liquidity, loopholes, a nine-quarter capital path and a
reverse stress test.

Run: python integrated_stress_model.py   (add --fast for fewer simulations)
Outputs go to ./stress_output/. Illustrative only; not a forecast or investment advice.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, signal, special, stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

warnings.filterwarnings("ignore")

# =============================================================================
# 0. CONFIGURATION
# =============================================================================
SEED = 20261128
OUT = Path("stress_output")
N_CALM = 2520  # ~10y of daily history up to the as-of date
N_STRESS = 63  # the scenario unfolds over one quarter after the as-of date
ASOF_DATE = "2026-11-27"

FACTORS = ["TECH_EQ", "BROAD_EQ", "UST10Y", "IG_OAS", "HY_OAS", "USD", "WTI", "EQ_VOL"]
F_UNIT = ["log-ret", "log-ret", "bp", "bp", "bp", "log-ret", "log-ret", "vol pts"]
LOG_IDX = [0, 1, 5, 6]
K = len(FACTORS)

# As-of levels anchored to ACTUAL US market data (latest available, 12-19 Nov 2026):
#   Nasdaq Composite 25,136 and S&P 500 7,562 (13 Nov close); UST 10y 5.15% (13 Nov);
#   ICE BofA US Corporate OAS 0.90% (11 Nov) and US High Yield OAS 3.20% (12 Nov), FRED;
#   US Dollar Index ~104 (19 Nov); WTI $86.6 (12 Nov); VIX 19.45 (10 Nov).
# The daily HISTORY before the as-of date is still synthetic; only its end point is real.
ASOF_LEVEL = np.array([25136.27, 7561.67, 5.15, 90.0, 320.0, 103.97, 86.59, 19.45])
_BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_FILE = _BASE / "data" / "market" / "us_market_daily_long.csv"
CURVE_FILE = _BASE / "data" / "market" / "us_treasury_curve_daily.csv"
# ICE BofA credit spreads are licensed data: kept in a private, git-ignored file and never shown in public outputs
ICE_FILE = _BASE / "data" / "private" / "ice_bofa_oas.csv"
ICE_COLS = ("BAMLC0A0CM", "BAMLH0A0HYM2")
PUBLIC_OUTPUTS = True  # True: printed tables and charts leave out ICE values and history (statistics derived from them stay)
try:
    import sys as _sys

    _sys.path.insert(0, str(_BASE))
    import rates_engine as RE
except Exception:  # the engine is optional; the simple repricing-gap ALM is the fallback
    RE = None
REAL_START = "2016-11-28"  # FRED keeps 10 years of daily S&P 500
DATA_MODE = "synthetic"  # becomes "real" when the data file is present
SERIES_SRC = {
    "NASDAQCOM": ("Nasdaq Composite", "Nasdaq via FRED"),
    "SP500": ("S&P 500", "S&P DJI via FRED"),
    "DGS10": ("10-year Treasury yield", "Federal Reserve H.15 via FRED"),
    "BAMLC0A0CM": ("ICE BofA US Corporate (IG) OAS", "ICE Data Indices via FRED"),
    "BAMLH0A0HYM2": ("ICE BofA US High Yield OAS", "ICE Data Indices via FRED"),
    "DTWEXBGS": ("Broad US dollar index (Fed)", "Federal Reserve H.10 via FRED"),
    "WTI_SPOT": ("WTI crude, spot", "US EIA"),
    "VIX": ("Cboe VIX", "Cboe"),
}
US_DATA_FALLBACK = [  # (factor, level, date, source)
    ("Nasdaq Composite", "25,136", "13 Nov 2026", "Nasdaq / AP"),
    ("S&P 500", "7,562", "13 Nov 2026", "S&P / AP"),
    ("10-year Treasury yield", "5.15%", "13 Nov 2026", "US Treasury / AP"),
    ("Fed funds target range", "3.75-4.00%", "28 Oct 2026", "Federal Reserve"),
    ("ICE BofA US Corporate (IG) OAS", "90bp", "11 Nov 2026", "ICE BofA via FRED"),
    ("ICE BofA US High Yield OAS", "320bp", "12 Nov 2026", "ICE BofA via FRED"),
    ("US Dollar Index", "~104", "19 Nov 2026", "ICE"),
    ("WTI crude", "$86.6", "12 Nov 2026", "NYMEX"),
    ("VIX", "19.45", "10 Nov 2026", "Cboe"),
]
US_DATA = list(US_DATA_FALLBACK)

# Daily volatilities (long-run, per regime)
VOL_CALM = np.array([0.0140, 0.0090, 6.0, 1.2, 7.0, 0.0040, 0.0200, 0.90])
VOL_STRESS = np.array([0.0340, 0.0220, 12.0, 5.5, 32.0, 0.0075, 0.0380, 2.80])

#                    TECH  BROAD  UST10  IG    HY    USD   WTI   VOL
CORR_CALM_RAW = np.array(
    [
        [1.00, 0.82, 0.15, -0.35, -0.50, -0.10, 0.20, -0.70],
        [0.82, 1.00, 0.18, -0.40, -0.55, -0.12, 0.30, -0.78],
        [0.15, 0.18, 1.00, -0.10, -0.15, 0.25, 0.15, -0.10],
        [-0.35, -0.40, -0.10, 1.00, 0.75, 0.05, -0.15, 0.40],
        [-0.50, -0.55, -0.15, 0.75, 1.00, 0.05, -0.30, 0.55],
        [-0.10, -0.12, 0.25, 0.05, 0.05, 1.00, -0.20, 0.05],
        [0.20, 0.30, 0.15, -0.15, -0.30, -0.20, 1.00, -0.20],
        [-0.70, -0.78, -0.10, 0.40, 0.55, 0.05, -0.20, 1.00],
    ]
)
# Stress regime: stock-bond correlation flips (yields UP while equities fall), USD falls with
# US assets ("sell America"), credit/equity/vol correlations tighten.
CORR_STRESS_RAW = np.array(
    [
        [1.00, 0.90, -0.35, -0.65, -0.75, 0.30, 0.45, -0.85],
        [0.90, 1.00, -0.30, -0.70, -0.80, 0.25, 0.50, -0.88],
        [-0.35, -0.30, 1.00, 0.35, 0.40, -0.30, -0.10, 0.30],
        [-0.65, -0.70, 0.35, 1.00, 0.88, -0.20, -0.35, 0.65],
        [-0.75, -0.80, 0.40, 0.88, 1.00, -0.25, -0.45, 0.75],
        [0.30, 0.25, -0.30, -0.20, -0.25, 1.00, 0.10, -0.25],
        [0.45, 0.50, -0.10, -0.35, -0.45, 0.10, 1.00, -0.40],
        [-0.85, -0.88, 0.30, 0.65, 0.75, -0.25, -0.40, 1.00],
    ]
)

SCENARIO = {
    "name": "AI Unwind meets the Bond Vigilantes",
    "horizon_days": N_STRESS,
    "short_rate_bp": 60.0,  # Fed hikes + front-end repricing (drives NII and the counterparty short rate)
    "shocks": np.array([np.log(0.65), np.log(0.82), 110.0, 120.0, 450.0, np.log(0.94), np.log(0.80), 22.0]),
    "narrative": [
        "Q4-26/Q1-27: AI capex guidance cut by two hyperscalers -> mega-cap tech de-rates 35%.",
        "Inflation stays hot; the Fed (3.75-4.00% after its September hike) hikes in December and signals more.",
        "Weak Treasury auctions + fiscal supply: term premium jumps, 10y +110bp (bonds fail to hedge).",
        "Foreign investors cut US exposure: USD index -6% while US yields rise.",
        "Private credit: SaaS borrowers miss covenants, BDC redemptions gated, marks cut ~12%.",
        "Public credit gaps wider from tight levels: IG +120bp, HY +450bp. Oil -20% from ~$87 as demand falls.",
    ],
}

SECTORS = ["Software/Tech", "Private Credit/BDC", "Commercial RE", "Consumer", "Energy", "Financials", "Industrials", "Utilities"]
# "True" loadings of each sector credit factor on standardised monthly market-factor moves.
# Used ONLY to generate the synthetic sector credit history; the model then re-estimates the
# loadings by OLS and derives the scenario's sector shocks from the market shocks (no hand-set z).
TRUE_SECTOR_LOADINGS = {
    "Software/Tech": {"TECH_EQ": 0.50, "HY_OAS": -0.30, "UST10Y": -0.05},
    "Private Credit/BDC": {"TECH_EQ": 0.25, "BROAD_EQ": 0.10, "HY_OAS": -0.40, "UST10Y": -0.10},
    "Commercial RE": {"BROAD_EQ": 0.20, "UST10Y": -0.35, "HY_OAS": -0.25},
    "Consumer": {"BROAD_EQ": 0.35, "HY_OAS": -0.25, "UST10Y": -0.10},
    "Energy": {"WTI": 0.55, "HY_OAS": -0.25},
    "Financials": {"BROAD_EQ": 0.30, "HY_OAS": -0.25, "IG_OAS": -0.15, "UST10Y": -0.05},
    "Industrials": {"BROAD_EQ": 0.40, "HY_OAS": -0.20, "WTI": 0.10},
    "Utilities": {"UST10Y": -0.25, "IG_OAS": -0.15, "BROAD_EQ": 0.10},
}
LOAN_HY_BETA, LOAN_SPREAD_DUR = 0.6, 3.0  # leveraged-loan spreads move ~60% of HY; spread duration 3y
CP_ASSET_CORR = 0.12  # asset correlation used to stress counterparty PDs

# ---------------------------------------------------------------------------------------------
# Illustrative institution (synthetic). $bn. Assets: (amount, 12m repricing share, duration yrs)
# Liabilities: (amount, rate beta, duration yrs, 30-day stressed run-off rate)
# ---------------------------------------------------------------------------------------------
BANK = dict(
    name="Illustrative universal bank (synthetic)",
    assets={
        "Cash & central bank reserves": (12.0, 1.00, 0.0),
        "AFS securities (UST/agency)": (16.0, 0.20, 3.5),
        "HTM securities": (10.0, 0.10, 6.0),
        "Reverse repo & securities borrowed": (15.0, 1.00, 0.1),
        "Trading assets": (22.0, 0.00, 0.0),
        "Derivative receivables (net)": (4.0, 0.00, 0.0),
        "Corporate loans (stress-tested book)": (None, 0.80, 0.5),  # = drawn balance of the loan book
        "Consumer & mortgage loans": (8.0, 0.30, 4.0),
        "Other assets": (3.0, 0.00, 0.0),
    },
    liabilities={"Insured deposits": (18.0, 0.25, 2.5, 0.05), "Uninsured & operational deposits": (21.0, 0.55, 1.0, 0.25), "Short-term wholesale unsecured": (7.0, 1.00, 0.25, 0.75), "Repo & securities lending": (17.0, 1.00, 0.05, 0.10), "Trading liabilities": (10.0, 0.00, 0.0, 0.0), "Derivative payables (net)": (3.5, 0.00, 0.0, 0.0), "Long-term debt": (13.0, 0.40, 4.5, 0.03)},
    total_equity=8.6,
    cet1_deductions=0.7,
    rwa=58.0,
    cet1_target=0.11,
    ppnr_q=0.60,
    fee_drop=0.20,
    tax=0.21,
    rwa_inflation=0.07,
    afs_hedged=0.35,
    afs_corp_share=0.15,
    afs_corp_spread_dur=4.0,
    deposit_replacement_spread=0.015,
    deriv_collateral_outflow=1.2,
    reverse_repo_inflow=0.5,
    planned_buyback_q=0.20,  # $bn of share buybacks planned per quarter (synthetic)
    ccp_im_posted=2.0,  # $bn initial margin posted at CCPs (synthetic); doubles in stress
    downgrade_collateral=1.0,  # $bn extra collateral owed under CSAs if we are downgraded one notch (synthetic)
    run_off_fast=0.50,  # uninsured-deposit run-off in 30 days at 2023 regional-bank speed
    dividend_q=0.10,  # $bn common dividend per quarter (synthetic)
    fee_drop_path=(0.20, 0.20, 0.15, 0.10, 0.05, 0.0, 0.0, 0.0, 0.0),  # fall in net non-interest revenue by quarter
    rwa_growth_path=(0.07, 0.01, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0),  # RWA inflation (Q1) then credit migration
    year2_z_share=0.75,  # year-two sector factor = half the year-one shock (losses keep emerging)
    base_ccf=0.60,
    stress_ccf=0.85,
)

RATINGS = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
PD_MODEL = np.array([0.0001, 0.0003, 0.0008, 0.0025, 0.0120, 0.0450, 0.2200])
SPREAD_BY_RATING = np.array([35, 50, 75, 130, 260, 420, 900], dtype=float)  # bp

_REPORT: list[str] = []
RESULTS: dict = {}  # filled by main() so other scripts (e.g. the report builder) can reuse results


def say(s: str = "") -> None:
    print(s)
    _REPORT.append(s)


def mm(x: float) -> str:
    return f"{x / 1e6:,.1f}"


def nearest_corr(C: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Eigenvalue-clipping projection to the nearest valid correlation matrix."""
    C = 0.5 * (C + C.T)
    w, V = np.linalg.eigh(C)
    C2 = V @ np.diag(np.clip(w, eps, None)) @ V.T
    d = np.sqrt(np.diag(C2))
    C2 = C2 / np.outer(d, d)
    np.fill_diagonal(C2, 1.0)
    return C2


CORR_CALM = nearest_corr(CORR_CALM_RAW)
CORR_STRESS = nearest_corr(CORR_STRESS_RAW)


# =============================================================================
# 1. SYNTHETIC MARKET HISTORY
# =============================================================================
def generate_history(rng: np.random.Generator):
    n = N_CALM + N_STRESS
    reg = np.zeros(n, dtype=int)
    for t in range(1, N_CALM):
        stay = 0.996 if reg[t - 1] == 0 else 0.97
        reg[t] = reg[t - 1] if rng.random() < stay else 1 - reg[t - 1]
    reg[640:705] = 1  # a "2020-style" crash episode
    reg[1760:1840] = 1  # a "2022-style" rates + credit episode
    reg[N_CALM:] = 1  # the scenario

    a_g, b_g, nu = 0.07, 0.91, 5.0
    chol = {0: np.linalg.cholesky(CORR_CALM), 1: np.linalg.cholesky(CORR_STRESS)}
    lr_var = {0: VOL_CALM**2, 1: VOL_STRESS**2}
    sig2 = VOL_CALM**2
    e_prev = np.zeros(K)
    shocks = np.empty((n, K))
    for t in range(n):
        r = reg[t]
        sig2 = (1 - a_g - b_g) * lr_var[r] + a_g * e_prev**2 + b_g * sig2
        z = chol[r] @ rng.standard_normal(K)
        z *= np.sqrt((nu - 2.0) / rng.chisquare(nu))  # unit-variance multivariate t
        e = np.sqrt(sig2) * z
        shocks[t] = e
        e_prev = e

    # Embed the scenario: keep the stressed noise but force the cumulative move to the scenario
    seg = shocks[N_CALM:]
    shocks[N_CALM:] = seg - seg.mean(0) + SCENARIO["shocks"] / N_STRESS

    kappa = np.array([0, 0, 0.003, 0.010, 0.010, 0, 0, 0.04])
    target = {0: np.array([0, 0, 4.2, 95, 330, 0, 0, 16.0]), 1: np.array([0, 0, 4.6, 150, 560, 0, 0, 30.0])}
    floors = {2: 0.5, 3: 30.0, 4: 150.0, 7: 9.0}
    lev = np.empty((n + 1, K))
    lev[0] = [100, 100, 4.2, 95, 330, 100, 60, 16]
    dX = np.empty((n, K))
    for t in range(n):
        x = shocks[t].copy()
        if t < N_CALM:
            gap = target[reg[t]] - lev[t]
            gap[2] *= 100.0
            x += kappa * gap
            for j, fl in floors.items():
                cur = lev[t, j] if j != 2 else lev[t, j] * 100
                flo = fl if j != 2 else fl * 100
                if cur + x[j] < flo:
                    x[j] = flo - cur
        dX[t] = x
        lev[t + 1] = lev[t]
        lev[t + 1, LOG_IDX] = lev[t, LOG_IDX] * np.exp(x[LOG_IDX])
        lev[t + 1, 2] = lev[t, 2] + x[2] / 100.0
        lev[t + 1, [3, 4, 7]] = lev[t, [3, 4, 7]] + x[[3, 4, 7]]

    # Re-anchor so the as-of date matches the illustrative current levels
    for j in range(K):
        if j in LOG_IDX:
            lev[:, j] *= ASOF_LEVEL[j] / lev[N_CALM, j]
        else:
            lev[:, j] += ASOF_LEVEL[j] - lev[N_CALM, j]

    start = pd.bdate_range(end=ASOF_DATE, periods=N_CALM + 1)[0]
    dates = pd.bdate_range(start=start, periods=n + 1)
    levels = pd.DataFrame(lev, index=dates, columns=FACTORS)
    changes = pd.DataFrame(dX, index=dates[1:], columns=FACTORS)
    return levels, changes, reg


# -----------------------------------------------------------------------------
# 1b. REAL US MARKET HISTORY (used whenever data/market/us_market_daily_long.csv exists)
# -----------------------------------------------------------------------------
def load_market_long():
    long = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True).sort_index()
    if ICE_FILE.exists():
        ice = pd.read_csv(ICE_FILE, index_col=0, parse_dates=True).sort_index()
        long = long.join(ice[list(ICE_COLS)], how="outer")
    return long


def real_factor_levels(long):
    d = long.loc[REAL_START:]
    d = d[d["SP500"].notna()].copy()  # US equity trading days
    d = long.loc[REAL_START:].ffill(limit=6).reindex(d.index)  # carry slower series (FX, oil) over holidays/lags
    d = d.dropna()
    lev = pd.DataFrame(index=d.index)
    lev["TECH_EQ"], lev["BROAD_EQ"] = d["NASDAQCOM"], d["SP500"]
    lev["UST10Y"] = d["DGS10"]
    lev["IG_OAS"], lev["HY_OAS"] = d["BAMLC0A0CM"] * 100, d["BAMLH0A0HYM2"] * 100
    lev["USD"], lev["WTI"], lev["EQ_VOL"] = d["DTWEXBGS"], d["WTI_SPOT"], d["VIX"]
    return lev


def level_changes(lev):
    ch = pd.DataFrame(index=lev.index[1:])
    for f in ("TECH_EQ", "BROAD_EQ", "USD"):
        ch[f] = np.diff(np.log(lev[f].values))
    ch["UST10Y"] = np.diff(lev["UST10Y"].values) * 100.0
    ch["IG_OAS"], ch["HY_OAS"] = np.diff(lev["IG_OAS"].values), np.diff(lev["HY_OAS"].values)
    ch["WTI"] = np.diff(np.log(np.maximum(lev["WTI"].values, 10.0)))  # floor: WTI spot was negative on 20 Apr 2020
    ch["EQ_VOL"] = np.diff(lev["EQ_VOL"].values)
    return ch[FACTORS]


def build_history(rng):
    """Real daily history to the as-of date, then a simulated scenario quarter calibrated to REAL stress days."""
    global N_CALM, ASOF_DATE, ASOF_LEVEL, US_DATA, DATA_MODE
    if not DATA_FILE.exists() or not ICE_FILE.exists():
        print(f"Real market data not complete (need {DATA_FILE.name} and {ICE_FILE.name}); running on synthetic market history instead.")
        return generate_history(rng)
    DATA_MODE = "real"
    long = load_market_long()
    lev = real_factor_levels(long)
    ch = level_changes(lev)
    N_CALM = len(ch)
    ASOF_DATE = str(lev.index[-1].date())
    ASOF_LEVEL = lev.iloc[-1].values.astype(float)
    US_DATA = []
    trading_days = long.index[long["DGS10"].notna() | long["SP500"].notna()]
    for col, (name, src) in SERIES_SRC.items():
        if PUBLIC_OUTPUTS and col in ICE_COLS:
            continue
        sr = long[col].dropna()
        if col in ICE_COLS:
            sr = sr[sr.index.isin(trading_days)]  # ICE repeats the prior value on market holidays
        v = sr.iloc[-1]
        txt = f"{v:,.2f}" if col in ("NASDAQCOM", "SP500", "DTWEXBGS") else f"{v * 100:,.0f}bp" if col.startswith("BAML") else f"{v:.2f}%" if col == "DGS10" else f"${v:,.2f}" if col == "WTI_SPOT" else f"{v:.2f}"
        US_DATA.append((name, txt, sr.index[-1].strftime("%d %b %Y"), src))
    US_DATA.insert(next(i for i, r in enumerate(US_DATA) if r[0].startswith("10-year")) + 1, ("Fed funds target range", "3.75-4.00%", "28 Oct 2026", "Federal Reserve FOMC"))
    reg_real = (lev["EQ_VOL"].values[1:] >= 28).astype(int)  # stress regime = VIX at or above 28
    # scenario quarter: multivariate-t noise with the covariance of real stress days, bridged to the scenario totals
    S = ch.values[reg_real == 1]
    L = np.linalg.cholesky(nearest_corr(np.corrcoef(S.T)))
    sd = S.std(0)
    nu = 4.0
    Z = (rng.standard_normal((N_STRESS, K)) @ L.T) / np.sqrt(rng.chisquare(nu, (N_STRESS, 1)) / nu) * np.sqrt((nu - 2) / nu)
    shocks = Z * sd * 0.6  # 0.6: keep the path noise below the drift
    shocks = shocks - shocks.mean(0) + SCENARIO["shocks"] / N_STRESS
    fut_idx = pd.bdate_range(lev.index[-1] + pd.Timedelta(days=1), periods=N_STRESS)
    fl = np.empty((N_STRESS, K))
    cur = ASOF_LEVEL.copy()
    for t in range(N_STRESS):
        x = shocks[t]
        cur = cur.copy()
        cur[LOG_IDX] = cur[LOG_IDX] * np.exp(x[LOG_IDX])
        cur[2] += x[2] / 100.0
        cur[[3, 4, 7]] += x[[3, 4, 7]]
        fl[t] = cur
    levels = pd.concat([lev, pd.DataFrame(fl, index=fut_idx, columns=FACTORS)])
    changes = pd.concat([ch, pd.DataFrame(shocks, index=fut_idx, columns=FACTORS)])
    reg = np.r_[reg_real, np.ones(N_STRESS, dtype=int)]
    return levels, changes, reg


EPISODES = [
    ("Global financial crisis", "2007-10-09", "2009-03-09"),
    ("US downgrade / euro crisis", "2011-07-22", "2011-10-03"),
    ("Oil and HY sell-off", "2015-06-01", "2016-02-11"),
    ("Q4 2018 Fed tightening", "2018-09-20", "2018-12-24"),
    ("COVID crash", "2020-02-19", "2020-03-23"),
    ("2022 inflation and rates shock", "2022-01-03", "2022-10-12"),
    ("Nov 2026 AI wobble (28 Oct-20 Nov)", "2026-10-28", "2026-11-20"),
]


def historical_episodes(long):
    """Peak-to-trough moves of each US factor in past stress episodes, from the real data file."""
    rows = []
    for name, a, b in EPISODES:
        seg = long.loc[a:b]
        f, l = seg.ffill().bfill().iloc[0], seg.ffill().iloc[-1]
        days = len(seg.dropna(subset=["VIX"]))
        rows.append(
            dict(episode=name, start=a, end=b, days=days, nasdaq_pct=(l.NASDAQCOM / f.NASDAQCOM - 1) * 100, ust10_bp=(l.DGS10 - f.DGS10) * 100, ig_bp=(l.BAMLC0A0CM - f.BAMLC0A0CM) * 100, hy_bp=(l.BAMLH0A0HYM2 - f.BAMLH0A0HYM2) * 100, hy_peak_bp=seg.BAMLH0A0HYM2.max() * 100, vix_peak=seg.VIX.max(), wti_pct=(l.WTI_SPOT / f.WTI_SPOT - 1) * 100 if f.WTI_SPOT > 0 and l.WTI_SPOT > 0 else np.nan)
        )
    df = pd.DataFrame(rows)
    sh = SCENARIO["shocks"]
    df.loc[len(df)] = dict(episode="This scenario (one quarter)", start=ASOF_DATE, end="", days=N_STRESS, nasdaq_pct=np.expm1(sh[0]) * 100, ust10_bp=sh[2], ig_bp=sh[3], hy_bp=sh[4], hy_peak_bp=ASOF_LEVEL[4] + sh[4], vix_peak=ASOF_LEVEL[7] + sh[7], wti_pct=np.expm1(sh[6]) * 100)
    return df


def rolling_relationships(long, win=252):
    """Rolling correlations that matter for hedging: equities vs Treasury yields, HY spreads and the dollar."""
    d = long[["NASDAQCOM", "DGS10", "BAMLH0A0HYM2", "DTWEXBGS"]].dropna()
    r = pd.DataFrame({"eqr": np.log(d.NASDAQCOM).diff(), "y10": d.DGS10.diff(), "hy": d.BAMLH0A0HYM2.diff(), "usd": np.log(d.DTWEXBGS).diff()}).dropna()
    out = pd.DataFrame({"eq_vs_yield": r["eqr"].rolling(win).corr(r["y10"]), "eq_vs_hy": r["eqr"].rolling(win).corr(r["hy"]), "eq_vs_usd": r["eqr"].rolling(win).corr(r["usd"])}).dropna()
    return out


# =============================================================================
# 2. TRADING BOOK (full revaluation)
# =============================================================================
def bs_put(S, K_, T, r, vol):
    S = np.asarray(S, float)
    vol = np.asarray(vol, float)
    sq = vol * np.sqrt(T)
    d1 = (np.log(S / K_) + (r + 0.5 * vol**2) * T) / sq
    d2 = d1 - sq
    return K_ * np.exp(-r * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1)


@dataclass
class TradingBook:
    tech_delta: float = 400e6  # $ long mega-cap tech (client facilitation inventory)
    broad_delta: float = 250e6  # $ long broad index
    dv01: float = 350e3  # $ per bp, long duration
    rate_gamma: float = 175.0  # $ per bp^2 (convexity)
    ig_cs01: float = 180e3  # $ per bp, long IG bonds
    hy_cs01: float = 90e3  # $ per bp, long HY bonds
    cdx_hy_cs01: float = -40e3  # $ per bp, bought CDX HY protection (hedge)
    usd_delta: float = 300e6  # $ long USD vs basket
    oil_delta: float = 120e6  # $ long WTI
    put_qty: float = 1.0e7  # short 6m 90% index puts (~$1bn notional)
    put_strike: float = 90.0
    put_T: float = 0.5
    put_vol0: float = 0.21  # ~VIX 19.5 plus downside skew for a 90% strike
    spot0: float = 100.0
    r: float = 0.045

    def components(self, dX: np.ndarray, horizon_days: int = 1) -> dict[str, np.ndarray]:
        dX = np.atleast_2d(dX)
        c = {
            "Tech equity": self.tech_delta * np.expm1(dX[:, 0]),
            "Broad equity": self.broad_delta * np.expm1(dX[:, 1]),
            "Rates (UST)": -self.dv01 * dX[:, 2] + self.rate_gamma * dX[:, 2] ** 2,
            "IG credit": -self.ig_cs01 * dX[:, 3],
            "HY credit": -self.hy_cs01 * dX[:, 4],
            "CDX HY hedge": -self.cdx_hy_cs01 * dX[:, 4],
            "USD FX": self.usd_delta * np.expm1(dX[:, 5]),
            "Oil": self.oil_delta * np.expm1(dX[:, 6]),
        }
        S1 = self.spot0 * np.exp(dX[:, 1])
        v1 = np.clip(self.put_vol0 + dX[:, 7] / 100.0, 0.03, 2.5)
        T1 = max(self.put_T - horizon_days / 252.0, 1e-4)
        p0 = bs_put(self.spot0, self.put_strike, self.put_T, self.r, self.put_vol0)
        p1 = bs_put(S1, self.put_strike, T1, self.r, v1)
        c["Short index puts"] = -self.put_qty * (p1 - p0)
        return c

    def pnl(self, dX: np.ndarray, horizon_days: int = 1) -> np.ndarray:
        return np.sum(list(self.components(dX, horizon_days).values()), axis=0)

    def sensitivities(self) -> np.ndarray:
        """Central finite-difference sensitivities ($ per unit factor move)."""
        h = np.array([1e-4, 1e-4, 0.1, 0.1, 0.1, 1e-4, 1e-4, 0.01])
        w = np.empty(K)
        for j in range(K):
            up, dn = np.zeros(K), np.zeros(K)
            up[j], dn[j] = h[j], -h[j]
            w[j] = (self.pnl(up, 0)[0] - self.pnl(dn, 0)[0]) / (2 * h[j])
        return w


# =============================================================================
# 3. MARKET RISK MEASURES
# =============================================================================
Z99, Z975 = stats.norm.ppf(0.99), stats.norm.ppf(0.975)


def hs_var_es(pnl, a_var=0.99, a_es=0.975):
    loss = -np.asarray(pnl)
    v = np.quantile(loss, a_var)
    q = np.quantile(loss, a_es)
    return v, q, loss[loss >= q].mean()


def brw_var_es(pnl, lam=0.995):
    """Boudoukh-Richardson-Whitelaw age-weighted historical simulation."""
    n = len(pnl)
    w = lam ** np.arange(n - 1, -1, -1)
    w /= w.sum()
    loss = -np.asarray(pnl)
    o = np.argsort(loss)[::-1]
    L, wo = loss[o], w[o]
    cw = np.cumsum(wo)
    v99 = L[min(np.searchsorted(cw, 0.01), n - 1)]
    v975 = L[min(np.searchsorted(cw, 0.025), n - 1)]
    m = cw <= 0.025
    es = (L[m] * wo[m]).sum() / wo[m].sum() if m.any() else v975
    return v99, v975, es


def cornish_fisher_var(pnl, a=0.99):
    loss = -np.asarray(pnl)
    mu, sd = loss.mean(), loss.std(ddof=1)
    S, Kx = stats.skew(loss), stats.kurtosis(loss)
    z = stats.norm.ppf(a)
    zcf = z + (z**2 - 1) * S / 6 + (z**3 - 3 * z) * Kx / 24 - (2 * z**3 - 5 * z) * S**2 / 36
    return mu + sd * zcf, S, Kx


def ewma_cov(X, lam=0.97):
    X = np.asarray(X)
    w = lam ** np.arange(len(X) - 1, -1, -1)
    w /= w.sum()
    Xc = X - (w[:, None] * X).sum(0)
    return (w[:, None] * Xc).T @ Xc


def garch_filter(x, params):
    w, a, b = params
    u = np.empty_like(x)
    u[0] = x.var()
    u[1:] = w + a * x[:-1] ** 2
    h = signal.lfilter([1.0], [1.0, -b], u)
    return h, w + a * x[-1] ** 2 + b * h[-1]


def garch_fit(x):
    """Gaussian QMLE for GARCH(1,1) (scaled for numerical stability)."""
    s = x.std()
    y = x / s

    def nll(p):
        w, a, b = p
        if w <= 0 or a < 0 or b < 0 or a + b >= 0.999:
            return 1e10
        h, _ = garch_filter(y, (w, a, b))
        if np.any(h <= 0):
            return 1e10
        return 0.5 * np.sum(np.log(h) + y**2 / h)

    res = optimize.minimize(nll, x0=[0.05, 0.08, 0.88], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 600})
    w, a, b = res.x
    return (w * s**2, a, b)


def fhs_var_es(x, params):
    """Filtered historical simulation: GARCH-standardised residuals rescaled by sigma_{t+1}."""
    h, hn = garch_filter(x, params)
    zl = -(x / np.sqrt(h))
    sig = np.sqrt(hn)
    q975 = np.quantile(zl, 0.975)
    return sig * np.quantile(zl, 0.99), sig * q975, sig * zl[zl >= q975].mean(), sig


def evt_pot(pnl, u_q=0.95, q=0.99, q_es=0.975):
    """Peaks-over-threshold with a Generalised Pareto tail."""
    loss = -np.asarray(pnl)
    u = np.quantile(loss, u_q)
    exc = loss[loss > u] - u
    xi, _, beta = stats.genpareto.fit(exc, floc=0)
    n, nu = len(loss), len(exc)

    def var_at(p):
        if abs(xi) < 1e-6:
            return u - beta * np.log((n / nu) * (1 - p))
        return u + beta / xi * (((n / nu) * (1 - p)) ** (-xi) - 1)

    v99, v975 = var_at(q), var_at(q_es)
    es975 = (v975 + beta - xi * u) / (1 - xi)
    return dict(u=u, xi=xi, beta=beta, n_exc=nu, VaR99=v99, VaR975=v975, ES975=es975, exc=exc)


def fit_t_copula(X, nus=(2.5, 3, 4, 5, 6, 8, 10, 15, 25)):
    """Kendall-tau correlation + profile likelihood for nu. Returns R, nu, marginal params."""
    n, k = X.shape
    U = (stats.rankdata(X, axis=0)) / (n + 1)
    tau = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            tau[i, j] = tau[j, i] = stats.kendalltau(X[:, i], X[:, j])[0]
    R = nearest_corr(np.sin(np.pi * tau / 2))
    best = (None, -np.inf)
    lls = {}
    for nu in nus:
        Z = stats.t.ppf(U, nu)
        ll = stats.multivariate_t(loc=np.zeros(k), shape=R, df=nu).logpdf(Z).sum() - stats.t.logpdf(Z, nu).sum()
        lls[nu] = ll
        if ll > best[1]:
            best = (nu, ll)
    margins = [stats.t.fit(X[:, j]) for j in range(k)]
    return R, best[0], margins, lls


def mc_tcopula_pnl(book, R, nu, margins, rng, n_sims, horizon=10):
    k = len(margins)
    mvt = stats.multivariate_t(loc=np.zeros(k), shape=R, df=nu)
    total = np.zeros((n_sims, k))
    for _ in range(horizon):
        Z = mvt.rvs(size=n_sims, random_state=rng)
        U = np.clip(stats.t.cdf(Z, nu), 1e-10, 1 - 1e-10)
        for j, (df, loc, sc) in enumerate(margins):
            total[:, j] += stats.t.ppf(U[:, j], df, loc=loc, scale=sc)
    return book.pnl(total, horizon_days=horizon), total


def liquidity_cost(stressed: bool):
    """Bangia et al. exogenous liquidity cost: 0.5 * sum MV * (mu_spread + 2.33 sd_spread)."""
    pos = {  # MV ($), normal (mu, sd) bp, stressed (mu, sd) bp  -- full bid/ask spread
        "Tech equity": (400e6, (2, 1), (8, 5)),
        "Broad equity": (250e6, (1, 0.5), (5, 3)),
        "UST bonds": (437e6, (1, 0.5), (4, 3)),
        "IG bonds": (257e6, (25, 8), (80, 35)),
        "HY bonds": (225e6, (50, 15), (200, 90)),
        "CDX HY": (89e6, (2, 1), (8, 4)),
        "USD FX": (300e6, (0.5, 0.2), (2, 1)),
        "Oil": (120e6, (3, 1), (15, 8)),
        "Index puts (premium)": (60e6, (40, 15), (150, 60)),
    }
    out = {}
    for k_, (mv, nrm, strs) in pos.items():
        mu, sd = strs if stressed else nrm
        out[k_] = 0.5 * mv * (mu + 2.33 * sd) / 1e4
    return out


# -----------------------------------------------------------------------------
# 3b. TRANSACTION-COST MODEL
#   cost = half bid-ask spread  +  market impact  (square-root law: Y * sigma_daily * sqrt(daily trade / ADV))
#   trades are spread over days so that daily volume <= participation * ADV.
#   Stress: spreads x multiple (calibrated to the March 2020 / 2022 widening of US bid-ask spreads),
#   ADV halves, and volatility = REAL stress-day volatility (VIX >= 28) from the market data.
# -----------------------------------------------------------------------------
TC_POSITIONS = {  # name: (size $, half-spread bp calm, stress multiple, ADV $ calm, factor index, price duration)
    "Tech equity": (400e6, 1.0, 4.0, 30e9, 0, None),
    "Broad equity": (250e6, 0.5, 4.0, 80e9, 1, None),
    "US Treasuries": (437e6, 0.4, 5.0, 150e9, 2, 8.0),
    "IG corporate bonds": (257e6, 12.0, 5.0, 1.5e9, 3, 7.0),
    "HY corporate bonds": (225e6, 30.0, 5.0, 0.4e9, 4, 4.0),
    "CDX HY protection": (89e6, 2.0, 4.0, 8e9, 4, 4.5),
    "USD FX": (300e6, 0.3, 4.0, 500e9, 5, None),
    "WTI futures": (120e6, 1.0, 4.0, 20e9, 6, None),
}
TC_IMPACT_Y, TC_PARTICIPATION, TC_ADV_STRESS = 0.8, 0.20, 0.5
TC_OPTION_VOL_HALF_SPREAD = (0.2, 1.0)  # vol points, calm / stress
TC_FUT_HALF_SPREAD_BP = (0.5, 2.0)  # S&P futures, calm / stress
TC_SWAP_HALF_SPREAD_BP = (0.25, 1.25)  # interest-rate swaps (bp of DV01), calm / stress
TC_LOAN_CONCESSION = (0.0075, 0.06)  # price give-up selling leveraged/private loans, calm / stress
TC_LOAN_SALEABLE_STRESS = 0.5  # share of a loan sale that can be executed within the quarter in stress


def exec_cost(Q, hs_bp, sigma, adv, part=TC_PARTICIPATION, Y=TC_IMPACT_Y):
    days = max(1.0, Q / (part * adv))
    q = Q / days
    return Q * hs_bp / 1e4, Q * Y * sigma * np.sqrt(q / adv), days, Q * sigma * np.sqrt(days / 3.0)


def factor_vols(changes, reg):
    X, r = changes.values[:N_CALM], reg[:N_CALM]
    return X[r == 0].std(0), X[r == 1].std(0)


def tcost_positions(book, changes, reg, frac=1.0):
    sd_c, sd_s = factor_vols(changes, reg)
    sig = lambda sd, i, dur: sd[i] * dur / 1e4 if dur else sd[i]
    rows = []
    for name, (mv, hs, mult, adv, i, dur) in TC_POSITIONS.items():
        Q = mv * frac
        c = exec_cost(Q, hs, sig(sd_c, i, dur), adv)
        st = exec_cost(Q, hs * mult, sig(sd_s, i, dur), adv * TC_ADV_STRESS)
        rows.append(dict(position=name, size_mm=Q / 1e6, calm_mm=(c[0] + c[1]) / 1e6, stress_mm=(st[0] + st[1]) / 1e6, calm_days=c[2], stress_days=st[2], stress_timing_risk_mm=st[3] / 1e6))

    # sold index puts: buy back at the vol bid-ask (vega x half-spread), vega at calm vs post-shock state
    def vega(S, vol):
        return book.put_qty * (bs_put(S, book.put_strike, book.put_T, book.r, vol + 0.005) - bs_put(S, book.put_strike, book.put_T, book.r, vol - 0.005))

    v_c = vega(book.spot0, book.put_vol0)
    S_s = book.spot0 * np.exp(SCENARIO["shocks"][1])
    v_s = vega(S_s, book.put_vol0 + SCENARIO["shocks"][7] / 100)
    prem = book.put_qty * bs_put(book.spot0, book.put_strike, book.put_T, book.r, book.put_vol0)
    rows.append(dict(position="Sold index puts (buy back)", size_mm=book.put_qty * book.spot0 * frac / 1e6, calm_mm=v_c * TC_OPTION_VOL_HALF_SPREAD[0] * frac / 1e6, stress_mm=v_s * TC_OPTION_VOL_HALF_SPREAD[1] * frac / 1e6, calm_days=1.0, stress_days=1.0, stress_timing_risk_mm=np.nan))
    return pd.DataFrame(rows)


def put_hedge_cost(book, levels):
    """Cost of delta-hedging the sold puts daily along the simulated scenario path (S&P futures, stressed spread)."""
    path = levels.iloc[N_CALM:]
    S = book.spot0 * path["BROAD_EQ"].values / path["BROAD_EQ"].values[0]
    vol = np.clip(book.put_vol0 + (path["EQ_VOL"].values - path["EQ_VOL"].values[0]) / 100, 0.05, 2.0)
    T = np.maximum(book.put_T - np.arange(len(S)) / 252, 1e-3)
    d1 = (np.log(S / book.put_strike) + (book.r + 0.5 * vol**2) * T) / (vol * np.sqrt(T))
    delta = stats.norm.cdf(d1) - 1.0
    traded = np.abs(np.diff(delta)) * book.put_qty * S[1:]
    calm = traded.sum() * TC_FUT_HALF_SPREAD_BP[0] / 1e4
    stress = traded.sum() * TC_FUT_HALF_SPREAD_BP[1] / 1e4
    return dict(notional_traded_mm=traded.sum() / 1e6, calm_mm=calm / 1e6, stress_mm=stress / 1e6, delta_start=delta[0], delta_end=delta[-1])


# =============================================================================
# 4. BACKTESTING
# =============================================================================
def kupiec_pof(x, T, p):
    ph = x / T
    ll0 = special.xlogy(T - x, 1 - p) + special.xlogy(x, p)
    ll1 = special.xlogy(T - x, 1 - ph) + special.xlogy(x, ph)
    LR = -2 * (ll0 - ll1)
    return LR, stats.chi2.sf(LR, 1)


def christoffersen(I):
    I = np.asarray(I, int)
    a, b = I[:-1], I[1:]
    n00 = np.sum((a == 0) & (b == 0))
    n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0))
    n11 = np.sum((a == 1) & (b == 1))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_ind = special.xlogy(n00, 1 - pi0) + special.xlogy(n01, pi0) + special.xlogy(n10, 1 - pi1) + special.xlogy(n11, pi1)
    ll0 = special.xlogy(n00 + n10, 1 - pi) + special.xlogy(n01 + n11, pi)
    LR = -2 * (ll0 - ll_ind)
    return LR, stats.chi2.sf(LR, 1)


def traffic_light(x250):
    return "GREEN" if x250 <= 4 else ("YELLOW" if x250 <= 9 else "RED")


def acerbi_szekely_z2(pnl, var975, es975, alpha=0.025):
    """Z2 = sum(X_t I_t / (T alpha ES_t)) + 1 ; H0: E[Z2]=0. Negative -> ES too low.
    Indicative critical values (Acerbi & Szekely 2014): -0.70 (5%), -1.80 (0.01%)."""
    I = (pnl < -var975).astype(float)
    T = len(pnl)
    z2 = np.sum(pnl * I / (T * alpha * es975)) + 1.0
    zone = "GREEN" if z2 > -0.70 else ("YELLOW" if z2 > -1.80 else "RED")
    return z2, zone


def lopez_loss(pnl, var):
    loss = -pnl
    return np.mean(np.where(loss > var, 1 + (loss - var) ** 2 / np.var(loss), 0.0))


MODELS = ["HS-500", "BRW-0.995", "EWMA-0.94", "FHS-GARCH"]


def rolling_backtest(pnl, start=1000, hs_win=500, garch_win=1000, refit_every=50):
    n = len(pnl)
    idx = np.arange(start, n)
    res = {m: {k_: np.empty(len(idx)) for k_ in ("VaR99", "VaR975", "ES975")} for m in MODELS}
    lam = 0.94
    ew = np.empty(n)
    ew[0] = pnl[:250].var()
    for t in range(1, n):
        ew[t] = lam * ew[t - 1] + (1 - lam) * pnl[t - 1] ** 2
    params = None
    phi975 = stats.norm.pdf(Z975)
    for k_, t in enumerate(idx):
        win = pnl[t - hs_win : t]
        v99, v975, es = hs_var_es(win)
        res["HS-500"]["VaR99"][k_], res["HS-500"]["VaR975"][k_], res["HS-500"]["ES975"][k_] = v99, v975, es
        v99, v975, es = brw_var_es(win)
        res["BRW-0.995"]["VaR99"][k_], res["BRW-0.995"]["VaR975"][k_], res["BRW-0.995"]["ES975"][k_] = v99, v975, es
        s = np.sqrt(ew[t])
        res["EWMA-0.94"]["VaR99"][k_] = s * Z99
        res["EWMA-0.94"]["VaR975"][k_] = s * Z975
        res["EWMA-0.94"]["ES975"][k_] = s * phi975 / 0.025
        gw = pnl[t - garch_win : t]
        if k_ % refit_every == 0:
            params = garch_fit(gw)
        v99, v975, es, _ = fhs_var_es(gw, params)
        res["FHS-GARCH"]["VaR99"][k_], res["FHS-GARCH"]["VaR975"][k_], res["FHS-GARCH"]["ES975"][k_] = v99, v975, es
    return idx, res


def summarize_backtest(pnl_bt, res, label, sl=slice(None)):
    rows = []
    end = sl.stop if sl.stop is not None else len(pnl_bt)
    for m in MODELS:
        I_full = -pnl_bt > res[m]["VaR99"]
        x250 = int(I_full[max(end - 250, 0) : end].sum())
        p = pnl_bt[sl]
        v99, v975, es = res[m]["VaR99"][sl], res[m]["VaR975"][sl], res[m]["ES975"][sl]
        I = -p > v99
        T, x = len(p), int(I.sum())
        LRuc, puc = kupiec_pof(x, T, 0.01)
        LRind, pind = christoffersen(I)
        LRcc = LRuc + LRind
        pcc = stats.chi2.sf(LRcc, 2)
        z2, z2zone = acerbi_szekely_z2(p, v975, es)
        rows.append(dict(window=label, model=m, days=T, exceptions=x, expected=round(0.01 * T, 1), kupiec_p=puc, christoffersen_p=pind, cond_cov_p=pcc, exc_trailing_250=x250, traffic_light=traffic_light(x250), AS_Z2=z2, ES_zone=z2zone, lopez=lopez_loss(p, v99), avg_VaR99_mm=v99.mean() / 1e6))
    return pd.DataFrame(rows)


# =============================================================================
# 5. COUNTERPARTY CREDIT RISK
# =============================================================================
CP_DRIVERS = ["r", "tech", "broad", "oil", "fx", "loan"]
CP_PARAMS = {
    "calm": dict(vol=np.array([0.012, 0.25, 0.16, 0.35, 0.08, 0.06]), a=0.15, b=0.040, corr=nearest_corr(np.array([[1.00, 0.10, 0.10, 0.10, -0.15, 0.05], [0.10, 1.00, 0.85, 0.25, -0.05, 0.45], [0.10, 0.85, 1.00, 0.30, -0.05, 0.50], [0.10, 0.25, 0.30, 1.00, 0.10, 0.25], [-0.15, -0.05, -0.05, 0.10, 1.00, 0.00], [0.05, 0.45, 0.50, 0.25, 0.00, 1.00]]))),
    "stress": dict(vol=np.array([0.020, 0.55, 0.38, 0.55, 0.12, 0.16]), a=0.15, b=0.050, corr=nearest_corr(np.array([[1.00, -0.30, -0.30, -0.05, 0.30, -0.35], [-0.30, 1.00, 0.92, 0.45, 0.25, 0.75], [-0.30, 0.92, 1.00, 0.50, 0.20, 0.80], [-0.05, 0.45, 0.50, 1.00, 0.10, 0.45], [0.30, 0.25, 0.20, 0.10, 1.00, 0.15], [-0.35, 0.75, 0.80, 0.45, 0.15, 1.00]]))),
}
CP_BASE_STATE = dict(r=0.03875, tech=1.0, broad=1.0, oil=86.59, fx=1.0986, loan=1.0)  # fed funds mid, WTI, EURUSD (19 Nov)


def cp_stress_state():
    """Post-shock starting state for exposure simulation, derived from the scenario shocks."""
    sh = SCENARIO["shocks"]
    b = CP_BASE_STATE
    return dict(r=b["r"] + SCENARIO["short_rate_bp"] / 1e4, tech=b["tech"] * np.exp(sh[0]), broad=b["broad"] * np.exp(sh[1]), oil=b["oil"] * np.exp(sh[6]), fx=b["fx"] / np.exp(sh[5]), loan=b["loan"] * (1 - LOAN_SPREAD_DUR * LOAN_HY_BETA * sh[4] / 1e4))


def derived_stress_cds(base_bp, z, rho=CP_ASSET_CORR, R=0.40):
    """Stressed CDS from the base spread: hazard -> 1y PD -> Vasicek conditional PD at the
    counterparty's sector factor z -> hazard -> spread (credit-triangle)."""
    lam = base_bp / 1e4 / (1 - R)
    pd1 = 1 - np.exp(-lam)
    pdc = stats.norm.cdf((stats.norm.ppf(pd1) - np.sqrt(rho) * z) / np.sqrt(1 - rho))
    return -np.log(1 - pdc) * (1 - R) * 1e4, pd1, pdc


COUNTERPARTIES = {
    "Helix Macro Fund": dict(code="HF", sector="Financials", credit_factor="Software/Tech", cds=180, csa=True, th=50e6, im=40e6, mpor=2, wwr=("tech", 3.0), mat=2.0, desc="Equity TRS: fund long $800mm mega-cap tech"),
    "Northbridge Direct Lending BDC": dict(code="BDC", sector="Private Credit/BDC", credit_factor="Private Credit/BDC", cds=220, csa=True, th=25e6, im=30e6, mpor=2, wwr=("loan", 2.5), mat=2.0, desc="Financing TRS: BDC long $600mm loan portfolio"),
    "Cascade Regional Bancorp": dict(code="REG", sector="Financials", credit_factor="Commercial RE", cds=140, csa=True, th=50e6, im=0.0, mpor=2, wwr=None, mat=5.0, desc="5y IRS $1.5bn, client pays fixed"),
    "Permian Basin Energy": dict(code="NRG", sector="Energy", credit_factor="Energy", cds=260, csa=False, th=0.0, im=0.0, mpor=0, wwr=None, mat=1.5, desc="Oil swap 8mm bbl, client sells fixed (uncollateralised)"),
    "Lakeshore State Pension Fund": dict(code="PEN", sector="Financials", credit_factor="Utilities", cds=25, csa=True, th=0.0, im=0.0, mpor=2, wwr=None, mat=1.5, desc="FX forward: client buys EUR 1bn vs USD"),
    "Vertex SaaS Holdings": dict(code="SAAS", sector="Software/Tech", credit_factor="Software/Tech", cds=340, csa=False, th=0.0, im=0.0, mpor=0, wwr=None, mat=3.0, desc="3y IRS $500mm, client pays fixed (uncollateralised)"),
}
CP_T, CP_STEPS, CP_R, CP_RF = 2.0, 104, 0.40, 0.04


def vasicek_P(r, tau, a, b, sig):
    B = (1 - np.exp(-a * tau)) / a
    A = np.exp((b - sig**2 / (2 * a**2)) * (B - tau) - sig**2 * B**2 / (4 * a))
    return A * np.exp(-B * r)


def par_rate(r0, mat, a, b, sig):
    Ps = np.array([vasicek_P(r0, T, a, b, sig) for T in range(1, mat + 1)])
    return (1 - Ps[-1]) / Ps.sum()


def swap_mtm(r, t, N, Kfix, mat, receive_fixed, a, b, sig):
    V = np.zeros_like(r)
    for j, tj in enumerate(t):
        if tj >= mat:
            continue
        pay = np.arange(1, mat + 1, dtype=float)
        pay = pay[pay > tj]
        Ps = np.stack([vasicek_P(r[:, j], T - tj, a, b, sig) for T in pay], 1)
        acc = np.ones(len(pay))
        acc[0] = pay[0] - tj  # accrue fixed from t, consistent with float leg valued at par
        fixed = Kfix * (Ps * acc).sum(1)
        flt = 1 - Ps[:, -1]
        V[:, j] = N * (fixed - flt) * (1 if receive_fixed else -1)
    return V


def simulate_cp_paths(rng, n_paths, regime, start):
    p = CP_PARAMS[regime]
    dt = CP_T / CP_STEPS
    t = np.linspace(0, CP_T, CP_STEPS + 1)
    Z = rng.standard_normal((n_paths, CP_STEPS, 6)) @ np.linalg.cholesky(p["corr"]).T
    a, b, sr = p["a"], p["b"], p["vol"][0]
    r = np.empty((n_paths, CP_STEPS + 1))
    r[:, 0] = start["r"]
    ea = np.exp(-a * dt)
    sd = sr * np.sqrt((1 - np.exp(-2 * a * dt)) / (2 * a))
    for j in range(CP_STEPS):
        r[:, j + 1] = r[:, j] * ea + b * (1 - ea) + sd * Z[:, j, 0]
    paths = {"r": r}
    drift = dict(tech=0.04, broad=0.04, oil=0.0, fx=0.0, loan=0.02)
    for i, name in enumerate(CP_DRIVERS[1:], start=1):
        s = p["vol"][i]
        inc = (drift[name] - 0.5 * s * s) * dt + s * np.sqrt(dt) * Z[:, :, i]
        paths[name] = start[name] * np.exp(np.concatenate([np.zeros((n_paths, 1)), np.cumsum(inc, 1)], 1))
    return t, paths


def cp_mtm(code, P, t, ref, regime):
    p = CP_PARAMS[regime]
    a, b, sr = p["a"], p["b"], p["vol"][0]
    if code == "HF":
        return -800e6 * (P["tech"] / ref["tech"] - 1)
    if code == "BDC":
        return -600e6 * (P["loan"] / ref["loan"] - 1)
    if code == "REG":
        return swap_mtm(P["r"], t, 1.5e9, ref["K5"], 5, True, a, b, sr)
    if code == "NRG":
        vol_rem = 8e6 * np.clip(1 - t / 1.5, 0, None)
        return vol_rem[None, :] * (P["oil"] - ref["oil"])
    if code == "PEN":
        return np.where(t[None, :] <= 1.5, -1e9 * (P["fx"] - ref["fx"]), 0.0)
    if code == "SAAS":
        return swap_mtm(P["r"], t, 0.5e9, ref["K3"], 3, True, a, b, sr)
    raise ValueError(code)


def exposure_profile(V, cp):
    if not cp["csa"]:
        return np.maximum(V, 0.0)
    L = cp["mpor"]
    Vlag = np.concatenate([np.zeros((V.shape[0], L)), V[:, :-L]], 1)  # collateral posted pre-shock = 0
    th = cp["th"]
    C = np.where(Vlag > th, Vlag - th, np.where(Vlag < -th, Vlag + th, 0.0))
    return np.maximum(V - C - cp["im"], 0.0)


def cva_flat(EE, t, spread_bp, R=CP_R, r=CP_RF):
    lam = spread_bp / 1e4 / (1 - R)
    S = np.exp(-lam * t)
    DF = np.exp(-r * t)
    return (1 - R) * np.sum(DF[1:] * EE[1:] * (S[:-1] - S[1:]))


def cva_wwr(E, X, xref, beta, t, spread_bp, R=CP_R, r=CP_RF):
    """Stochastic intensity lambda_t = c * (X_t/X_ref)^(-beta), c calibrated to CDS survival."""
    lam_cds = spread_bp / 1e4 / (1 - R)
    dt = np.diff(t)
    A = np.cumsum((X[:, 1:] / xref) ** (-beta) * dt, 1)
    target = np.exp(-lam_cds * t[-1])
    c = optimize.brentq(lambda c_: np.mean(np.exp(-c_ * A[:, -1])) - target, 1e-10, 50)
    S = np.exp(-np.concatenate([np.zeros((len(A), 1)), c * A], 1))
    DF = np.exp(-r * t)
    return (1 - R) * np.mean(np.sum(DF[1:] * E[:, 1:] * (S[:, :-1] - S[:, 1:]), 1))


def run_counterparty(rng, n_paths, z_by_sector):
    calm = CP_PARAMS["calm"]
    ref = dict(CP_BASE_STATE)
    ref["K5"] = par_rate(ref["r"], 5, calm["a"], calm["b"], calm["vol"][0])
    ref["K3"] = par_rate(ref["r"], 3, calm["a"], calm["b"], calm["vol"][0])
    out, profiles = [], {}
    sims = {}
    for label, regime, state in (("base", "calm", CP_BASE_STATE), ("stressed", "stress", cp_stress_state())):
        t, P = simulate_cp_paths(rng, n_paths, regime, state)
        sims[label] = (t, P, regime)
    for name, cp in COUNTERPARTIES.items():
        row = dict(counterparty=name, trade=cp["desc"], sector=cp["sector"], credit_factor=cp["credit_factor"])
        cds_s, pd_b, pd_s = derived_stress_cds(cp["cds"], z_by_sector[cp["credit_factor"]])
        for label, (t, P, regime) in sims.items():
            V = cp_mtm(cp["code"], P, t, ref, regime)
            E = exposure_profile(V, cp)
            E[:, t > cp["mat"] + 1e-9] = 0.0  # all trades (and collateral) settled after maturity
            EE = E.mean(0)
            PFE = np.quantile(E, 0.975, axis=0)
            yr = t <= 1.0 + 1e-9
            EPE = EE[yr].mean()
            EEPE = np.maximum.accumulate(EE[yr]).mean()
            spread = cp["cds"] if label == "base" else cds_s
            cva = cva_flat(EE, t, spread)
            cva_w = cva
            if cp["wwr"] is not None:
                drv, beta = cp["wwr"]
                cva_w = cva_wwr(E, P[drv], ref[drv], beta, t, spread)
            j_mpor = max(cp["mpor"], 1)
            gap_pfe = PFE[: j_mpor + 1].max()  # exposure before margin catches up
            row.update(
                {
                    f"{label}_MtM0_mm": V[:, 0].mean() / 1e6,
                    f"{label}_EPE_mm": EPE / 1e6,
                    f"{label}_EEPE_mm": EEPE / 1e6,
                    f"{label}_PeakPFE_mm": PFE.max() / 1e6,
                    f"{label}_PFE_at_MPOR_mm": gap_pfe / 1e6,
                    f"{label}_CDS_bp": spread,
                    f"{label}_PD1y_pct": (pd_b if label == "base" else pd_s) * 100,
                    f"{label}_CVA_noWWR_mm": cva / 1e6,
                    f"{label}_CVA_mm": cva_w / 1e6,
                    f"{label}_WWR_ratio": cva_w / cva if cva > 0 else np.nan,
                }
            )
            profiles[(name, label)] = (t, EE, PFE)
        out.append(row)
    return pd.DataFrame(out), profiles


# =============================================================================
# 6. MERTON STRUCTURAL MODEL
# =============================================================================
def merton(E, sigE, D, r=0.045, T=1.0):
    def eqs(x):
        V, sV = x
        if V <= 0 or sV <= 0:
            return [1e9, 1e9]
        d1 = (np.log(V / D) + (r + 0.5 * sV**2) * T) / (sV * np.sqrt(T))
        d2 = d1 - sV * np.sqrt(T)
        return [V * stats.norm.cdf(d1) - D * np.exp(-r * T) * stats.norm.cdf(d2) - E, stats.norm.cdf(d1) * sV * V - sigE * E]

    V, sV = optimize.fsolve(eqs, [E + D, sigE * E / (E + D)])
    DD = (np.log(V / D) + (r - 0.5 * sV**2) * T) / (sV * np.sqrt(T))
    return dict(V=V, sigV=sV, DD=DD, PD=stats.norm.cdf(-DD))


# =============================================================================
# 7. LOAN BOOK: migration + default, Gaussian & t copula
# =============================================================================
def transition_matrix():
    rel = np.array([[90.81, 8.33, 0.68, 0.06, 0.12, 0.00, 0.00], [0.70, 90.65, 7.79, 0.64, 0.06, 0.14, 0.02], [0.09, 2.27, 91.05, 5.52, 0.74, 0.26, 0.01], [0.02, 0.33, 5.95, 86.93, 5.30, 1.17, 0.12], [0.03, 0.14, 0.67, 7.73, 80.53, 8.84, 1.00], [0.00, 0.11, 0.24, 0.43, 6.48, 83.46, 4.07], [0.22, 0.00, 0.22, 1.30, 2.38, 11.24, 64.86]])
    rel = rel / rel.sum(1, keepdims=True)
    TM = np.zeros((7, 8))
    TM[:, :7] = rel * (1 - PD_MODEL)[:, None]
    TM[:, 7] = PD_MODEL
    return TM


def build_loan_book(rng, n=300):
    w = np.array([0.16, 0.10, 0.12, 0.14, 0.10, 0.14, 0.16, 0.08])
    rating_mix = {"Software/Tech": [0, 0.02, 0.08, 0.20, 0.30, 0.32, 0.08], "Private Credit/BDC": [0, 0, 0.04, 0.22, 0.38, 0.30, 0.06], "Commercial RE": [0, 0.03, 0.12, 0.35, 0.30, 0.16, 0.04], "Utilities": [0.03, 0.15, 0.40, 0.35, 0.06, 0.01, 0]}
    default_mix = [0.02, 0.06, 0.18, 0.34, 0.24, 0.13, 0.03]
    sec = rng.choice(len(SECTORS), n, p=w)
    rating = np.array([rng.choice(7, p=np.array(rating_mix.get(SECTORS[s], default_mix)) / np.sum(rating_mix.get(SECTORS[s], default_mix))) for s in sec])
    drawn = rng.lognormal(np.log(25e6), 0.8, n)
    undrawn = drawn * rng.uniform(0, 1.0, n)
    senior = rng.choice(3, n, p=[0.5, 0.4, 0.1])
    lgd = np.array([0.30, 0.45, 0.70])[senior]
    dur = rng.uniform(1.0, 5.0, n)
    pd_ = PD_MODEL[rating]
    rho = 0.12 * (1 - np.exp(-50 * pd_)) / (1 - np.exp(-50)) + 0.24 * (1 - (1 - np.exp(-50 * pd_)) / (1 - np.exp(-50)))
    df = pd.DataFrame(dict(sector=sec, sector_name=[SECTORS[s] for s in sec], rating=rating, rating_name=[RATINGS[r] for r in rating], drawn=drawn, undrawn=undrawn, lgd=lgd, dur=dur, pd=pd_, rho=rho))
    return df


def sector_corr():
    g = np.array([0.70, 0.70, 0.60, 0.65, 0.55, 0.70, 0.65, 0.45])
    C = np.outer(g, g)
    C[0, 1] += 0.15
    C[1, 0] += 0.15
    np.fill_diagonal(C, 1.0)
    return nearest_corr(C)


def simulate_credit_losses(book, rng, n_sims, copula="gauss", nu=6, z_fixed=None, z_matrix=None, ccf=0.60, ccf_default=0.75, chunk=5000):
    TM = transition_matrix()
    N = len(book)
    r_idx = book["rating"].values
    s_idx = book["sector"].values
    rho = book["rho"].values
    cum = np.cumsum(TM[r_idx][:, ::-1], 1)[:, :-1]  # cum probs from D upward (N, 7)
    cum = np.clip(cum, 1e-12, 1 - 1e-12)
    thr = stats.norm.ppf(cum) if copula == "gauss" else stats.t.ppf(cum, nu)
    Lc = np.linalg.cholesky(sector_corr())
    lgd_bar = book["lgd"].values
    ead_nd = book["drawn"].values + ccf * book["undrawn"].values
    ead_d = book["drawn"].values + ccf_default * book["undrawn"].values
    sp_old = SPREAD_BY_RATING[r_idx]
    dur = book["dur"].values
    losses, n_def, sec_loss = [], [], []
    done = 0
    while done < n_sims:
        m = min(chunk, n_sims - done)
        if z_matrix is not None:
            Z = z_matrix[done : done + m]
        elif z_fixed is not None:
            Z = np.tile(z_fixed, (m, 1))
        else:
            Z = rng.standard_normal((m, 8)) @ Lc.T
        Zs = Z[:, s_idx]
        X = np.sqrt(rho) * Zs + np.sqrt(1 - rho) * rng.standard_normal((m, N))
        if copula == "t":
            X = X / np.sqrt(rng.chisquare(nu, m) / nu)[:, None]
        k_ = (X[:, :, None] > thr[None, :, :]).sum(2)
        new = 7 - k_  # 0..6 rating, 7 = default
        default = new == 7
        lgd = stats.norm.cdf(stats.norm.ppf(lgd_bar) - 0.30 * Zs + 0.30 * rng.standard_normal((m, N)))
        sp_new = SPREAD_BY_RATING[np.minimum(new, 6)]
        mig = ead_nd * (sp_new - sp_old) / 1e4 * dur
        L = np.where(default, ead_d * lgd, mig)
        losses.append(L.sum(1))
        n_def.append(default.sum(1))
        sl = np.zeros((m, 8))
        for s in range(8):
            sl[:, s] = L[:, s_idx == s].sum(1)
        sec_loss.append(sl)
        done += m
    return np.concatenate(losses), np.concatenate(n_def), np.vstack(sec_loss)


def vasicek_asrf(book, q=0.999):
    pd_, rho = book["pd"].values, book["rho"].values
    ead = book["drawn"].values + 0.6 * book["undrawn"].values
    cpd = stats.norm.cdf((stats.norm.ppf(pd_) + np.sqrt(rho) * stats.norm.ppf(q)) / np.sqrt(1 - rho))
    el = (ead * book["lgd"].values * pd_).sum()
    ul = (ead * book["lgd"].values * (cpd - pd_)).sum()
    return el, ul


def conditional_pd(pd_, rho, z):
    return stats.norm.cdf((stats.norm.ppf(pd_) - np.sqrt(rho) * z) / np.sqrt(1 - rho))


# =============================================================================
# 8. PD MODEL BACKTEST
# =============================================================================
def pd_backtest(rng, years=10, n_obligors=3000):
    mix = np.array([0.02, 0.06, 0.18, 0.34, 0.24, 0.13, 0.03])
    miscal = np.array([1.0, 1.0, 1.0, 1.0, 1.15, 1.45, 1.15])  # "true" PD drift vs model (B grade too low)
    rho = 0.15
    rows = []
    scores, outcomes = [], []
    zy = rng.standard_normal(years)
    zy = (zy - zy.mean()) / zy.std()  # representative cycle: mean 0, sd 1
    zy[6] = min(zy.min(), -1.9)  # include one recession-like year
    for y in range(years):
        g = rng.choice(7, n_obligors, p=mix)
        pd_i = PD_MODEL[g] * rng.lognormal(0, 0.25, n_obligors)
        true_i = np.clip(pd_i * miscal[g] * rng.lognormal(-0.02, 0.2, n_obligors), 1e-6, 0.9)
        cpd = conditional_pd(true_i, rho, zy[y])
        d = rng.random(n_obligors) < cpd
        scores.append(pd_i)
        outcomes.append(d)
        for k_ in range(7):
            m = g == k_
            rows.append(dict(year=y, grade=RATINGS[k_], N=m.sum(), D=d[m].sum()))
    df = pd.DataFrame(rows).groupby("grade", sort=False)[["N", "D"]].sum().reindex(RATINGS)
    out = []
    hl = 0.0
    for k_, gname in enumerate(RATINGS):
        N_, D_ = int(df.loc[gname, "N"]), int(df.loc[gname, "D"])
        p = PD_MODEL[k_]
        p_binom = stats.binom.sf(D_ - 1, N_, p) if D_ > 0 else 1.0
        p_jeff = stats.beta.cdf(p, D_ + 0.5, N_ - D_ + 0.5)
        # Correlation-adjusted test: Monte Carlo distribution of the 10y pooled default rate under H0
        # (model PD, Vasicek one-factor with asset correlation rho, binomial sampling each year)
        zs = rng.standard_normal((20_000, years))
        cp_ = conditional_pd(np.full(zs.shape, p), rho, zs)
        sim_dr = rng.binomial(max(N_ // years, 1), cp_).sum(1) / (max(N_ // years, 1) * years)
        p_corr = np.mean(sim_dr >= D_ / N_)
        hl += (D_ - N_ * p) ** 2 / (N_ * p * (1 - p))
        out.append(dict(grade=gname, obligor_years=N_, defaults=D_, model_PD=p, observed_DR=D_ / N_, binomial_p=p_binom, jeffreys_p=p_jeff, corr_adj_p=p_corr, verdict="UNDER-ESTIMATED" if p_corr < 0.05 else ("flag (indep. tests only)" if p_jeff < 0.05 else "ok")))
    hl_p = stats.chi2.sf(hl, 7)
    s = np.concatenate(scores)
    o = np.concatenate(outcomes)
    ranks = stats.rankdata(s)
    n1, n0 = o.sum(), (~o).sum()
    auc = (ranks[o].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return pd.DataFrame(out), hl, hl_p, auc


# =============================================================================
# 9. INTEGRATION (market + credit) WITH COPULAS
# =============================================================================
def aggregate(loss_a, loss_b, rng, rho, n=200_000, copula="gauss", nu=4):
    C = np.array([[1, rho], [rho, 1]])
    Z = rng.standard_normal((n, 2)) @ np.linalg.cholesky(C).T
    if copula == "t":
        Z = Z / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
        U = stats.t.cdf(Z, nu)
    else:
        U = stats.norm.cdf(Z)
    qa = np.quantile(loss_a, U[:, 0])
    qb = np.quantile(loss_b, U[:, 1])
    return qa + qb


def var_es(loss, q):
    v = np.quantile(loss, q)
    return v, loss[loss >= v].mean()


# =============================================================================
# 10. REVERSE STRESS TEST
# =============================================================================
def reverse_stress(book, Sigma, target_loss, horizon):
    w = book.sensitivities()
    sp = np.sqrt(w @ Sigma @ w)
    x_lin = -target_loss * (Sigma @ w) / sp**2  # most-likely linear scenario
    f = lambda k_: book.pnl(k_ * x_lin, horizon)[0] + target_loss
    k_star = optimize.brentq(f, 0.05, 20.0)
    x = k_star * x_lin
    d = np.sqrt(x @ np.linalg.solve(Sigma, x))
    return x, d, k_star, target_loss / sp


# =============================================================================
# 10b. MARKET -> CREDIT LINK: sector credit factors regressed on market factors
# =============================================================================
def sector_credit_model(changes, rng, month=21):
    """Build a synthetic monthly sector credit-factor history, then RE-ESTIMATE its market betas by OLS.
    Returns betas (K x 8), R^2, t-stats, residual covariance and the monthly factor sd used to standardise."""
    X = changes.values[:N_CALM]
    m = N_CALM // month
    Xm = X[: m * month].reshape(m, month, K).sum(1)
    sd_m = Xm.std(0, ddof=1)
    Xs = (Xm - Xm.mean(0)) / sd_m
    Btrue = np.zeros((K, 8))
    for s_, name in enumerate(SECTORS):
        for f, b in TRUE_SECTOR_LOADINGS[name].items():
            Btrue[FACTORS.index(f), s_] = b
    fit = Xs @ Btrue
    v = fit.var(0)
    fit = fit * np.where(v > 0.85, np.sqrt(0.85 / v), 1.0)
    E = rng.standard_normal((m, 8)) @ np.linalg.cholesky(sector_corr()).T
    Zh = fit + E * np.sqrt(1 - fit.var(0))
    A = np.column_stack([np.ones(m), Xs])
    coef, *_ = np.linalg.lstsq(A, Zh, rcond=None)
    res = Zh - A @ coef
    dof = m - K - 1
    sig2 = (res**2).sum(0) / dof
    se = np.sqrt(np.outer(np.diag(np.linalg.inv(A.T @ A))[1:], sig2))
    return dict(B=coef[1:], alpha=coef[0], r2=1 - res.var(0) / Zh.var(0), tstat=coef[1:] / se, resid_cov=np.cov(res.T), sd_month=sd_m, n=m, z_hist=Zh)


def scenario_sector_z(scm):
    """Scenario sector shocks = fitted values of the regression at the standardised scenario moves.
    The default model's systematic factor is a ONE-YEAR shock, so market moves are standardised by annual
    volatility (monthly sd x sqrt(12)), assuming the quarter's moves are not reversed within the year."""
    sd_h = scm["sd_month"] * np.sqrt(12.0)
    x_std = SCENARIO["shocks"] / sd_h
    z = x_std @ scm["B"]
    band = 1.645 * np.sqrt(np.diag(scm["resid_cov"]))
    return z, x_std, band


def joint_simulation(book, lb, scm, changes, rng, n, nu=5, horizon=10):
    """ONE simulation: the same market draws drive trading P&L and (via the OLS betas) the sector credit
    factors of the loan book. Common chi-square mixing gives market/credit tail dependence."""
    cov_h = np.cov(changes.values[:N_CALM].T) * horizon
    W = rng.chisquare(nu, n) / nu
    X = (rng.standard_normal((n, K)) @ np.linalg.cholesky(cov_h).T) / np.sqrt(W)[:, None] * np.sqrt((nu - 2) / nu)
    mkt_loss = -book.pnl(X, horizon) * np.sqrt(250 / horizon)  # 1y static-book loss
    Xstd = X / np.sqrt(np.diag(cov_h))
    Lr = np.linalg.cholesky(scm["resid_cov"] + 1e-9 * np.eye(8))
    Zraw = Xstd @ scm["B"] + rng.standard_normal((n, 8)) @ Lr.T
    # Rank-transform each sector factor to N(0,1): keeps the dependence on the market draws (the copula)
    # while preserving the normal marginals the PD/migration thresholds are calibrated to.
    Z = stats.norm.ppf(stats.rankdata(Zraw, axis=0) / (n + 1))
    cr_loss, n_def, _ = simulate_credit_losses(lb, rng, n, "gauss", z_matrix=Z)
    return mkt_loss, cr_loss, Z


# =============================================================================
# 10c. THE INSTITUTION: balance sheet, ALM, liquidity, earnings, capital
# =============================================================================
def bank_balance_sheet(lb):
    a = {k: (lb["drawn"].sum() / 1e9 if v[0] is None else v[0], v[1], v[2]) for k, v in BANK["assets"].items()}
    L = dict(BANK["liabilities"])
    total_a = sum(v[0] for v in a.values())
    other = total_a - BANK["total_equity"] - sum(v[0] for v in L.values())
    L["Other liabilities"] = (other, 0.0, 0.0, 0.0)
    return a, L, total_a


def bank_alm(lb, rates=None):
    a, L, total_a = bank_balance_sheet(lb)
    b = BANK
    dys, dyl = SCENARIO["short_rate_bp"] / 1e4, SCENARIO["shocks"][2] / 1e4
    dig = SCENARIO["shocks"][3] / 1e4
    afs, afs_d = a["AFS securities (UST/agency)"][0], a["AFS securities (UST/agency)"][2]
    htm, htm_d = a["HTM securities"][0], a["HTM securities"][2]
    # Net interest income: 12-month repricing gap with deposit betas
    rsa = sum(v[0] * v[1] for v in a.values())
    rsl = sum(v[0] * v[1] for v in L.values())
    dnii_q = (rsa - rsl) * dys / 4
    # deposit flight replaced with wholesale funding at a spread
    flight = L["Uninsured & operational deposits"][0] * L["Uninsured & operational deposits"][3]
    funding_cost_q = flight * b["deposit_replacement_spread"] / 4
    # AFS mark-to-market through OCI (unhedged rate risk + corporate spread risk); HTM memo
    afs_loss = afs * afs_d * dyl * (1 - b["afs_hedged"]) + afs * b["afs_corp_share"] * b["afs_corp_spread_dur"] * dig
    htm_unreal = htm * htm_d * dyl
    # Economic value of equity (banking book; trading items excluded via duration 0)
    dy = lambda d: dys if d < 2 else dyl
    deve = -sum(v[0] * v[2] * dy(v[2]) for v in a.values()) + sum(v[0] * v[2] * dy(v[2]) for v in L.values())
    # 30-day liquidity stress
    undrawn = lb["undrawn"].sum() / 1e9
    outflows = {k: v[0] * v[3] for k, v in L.items() if v[3] > 0}
    outflows["Derivative collateral calls"] = b["deriv_collateral_outflow"]
    outflows["Credit-line drawdowns"] = (b["stress_ccf"] - b["base_ccf"]) * undrawn
    out_total = sum(outflows.values())
    inflow = min(a["Reverse repo & securities borrowed"][0] * b["reverse_repo_inflow"], 0.75 * out_total)
    if rates is not None:  # full cash-flow revaluation on the real Treasury curve (rates_engine)
        afs_loss = rates["afs_loss"]
        htm_unreal = rates["htm_pv0"] - rates["htm_pvs"]
        # the scenario result uses the bank's own static deposit betas; behavioural deposits are a loophole
        dnii_q = float(rates["nii_scen_static"][0] - rates["nii_base"][0])
        deve = rates["deve"]
    hqla_pre = a["Cash & central bank reserves"][0] + 0.98 * afs
    hqla_post = a["Cash & central bank reserves"][0] + 0.98 * (afs - afs_loss)
    net_out = out_total - inflow
    return dict(
        assets=a, liabilities=L, total_assets=total_a, dnii_q=dnii_q, funding_cost_q=funding_cost_q, afs_loss=afs_loss, htm_unreal=htm_unreal, deve=deve, outflows=outflows, out_total=out_total, inflow=inflow, net_out=net_out, hqla_pre=hqla_pre, hqla_post=hqla_post, coverage_pre=hqla_pre / net_out, coverage_post=hqla_post / net_out, survival_days=hqla_post / (net_out / 30), gap_12m=rsa - rsl
    )


def bank_capital(alm, losses_mm, rates=None):
    """CET1 bridge for the scenario quarter. losses_mm: dict of pre-tax P&L items ($, negative = loss)."""
    b = BANK
    cet1_0 = b["total_equity"] - b["cet1_deductions"]
    rwa_0, rwa_1 = b["rwa"], b["rwa"] * (1 + b["rwa_inflation"])
    t = b["tax"]
    if rates is not None:  # NII from the cash-flow engine; the rest of PPNR falls with fees and trading
        nii0 = float(rates["nii_base"][0])
        ppnr = float(rates["nii_scen_static"][0]) + (b["ppnr_q"] - nii0) * (1 - b["fee_drop"]) - alm["funding_cost_q"]
    else:
        ppnr = b["ppnr_q"] * (1 - b["fee_drop"]) + alm["dnii_q"] - alm["funding_cost_q"]
    items = {k: v / 1e9 * (1 - t) for k, v in losses_mm.items()}  # $ -> $bn, after tax
    items["AFS securities (OCI)"] = -alm["afs_loss"] * (1 - t)
    items["Stressed pre-provision earnings"] = ppnr * (1 - t)
    cet1_1 = cet1_0 + sum(items.values())
    r0, r1 = cet1_0 / rwa_0, cet1_1 / rwa_1
    bridge = {k: v / rwa_1 * 100 for k, v in items.items()}
    bridge["RWA inflation"] = (cet1_0 / rwa_1 - cet1_0 / rwa_0) * 100
    capacity_pre_tax = (cet1_0 + ppnr * (1 - t) - b["cet1_target"] * rwa_1) / (1 - t)
    return dict(cet1_0=cet1_0, cet1_1=cet1_1, rwa_0=rwa_0, rwa_1=rwa_1, ratio_0=r0, ratio_1=r1, ppnr=ppnr, items=items, bridge=bridge, headroom=cet1_1 - b["cet1_target"] * rwa_1, capacity_pre_tax=capacity_pre_tax)


# =============================================================================
# 11. CHARTS
# =============================================================================
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
C_BLUE, C_RED, C_GREY, C_ORANGE, C_GREEN, C_PURPLE = "#2563eb", "#dc2626", "#6b7280", "#ea580c", "#16a34a", "#7c3aed"


def shade_regimes(ax, dates, reg):
    in_s = False
    for i, r in enumerate(reg):
        if r and not in_s:
            s0, in_s = dates[i], True
        if not r and in_s:
            ax.axvspan(s0, dates[i], color=C_RED, alpha=0.08, lw=0)
            in_s = False
    if in_s:
        ax.axvspan(s0, dates[-1], color=C_RED, alpha=0.08, lw=0)


def chart_history(levels, reg):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    d = levels.index
    panels = [("TECH_EQ", "Tech equity index"), ("UST10Y", "UST 10y yield (%)"), ("WTI", "WTI oil ($/bbl)") if PUBLIC_OUTPUTS else ("HY_OAS", "HY OAS (bp)"), ("EQ_VOL", "Equity implied vol (pts)")]
    for ax, (col, ttl) in zip(axes.ravel(), panels):
        ax.plot(d, levels[col], color=C_BLUE, lw=0.9)
        shade_regimes(ax, d[1:], reg)
        ax.axvline(pd.Timestamp(ASOF_DATE), color="k", ls="--", lw=0.8)
        ax.set_title(ttl)
    fig.suptitle(("Real" if DATA_MODE == "real" else "Synthetic") + " market history (red = stress regime; dashed = as-of date, scenario after)", fontsize=11)
    fig.tight_layout()
    return fig


def chart_backtest(dates, pnl_bt, res):
    fig, ax = plt.subplots(figsize=(11, 5))
    n_show = 600
    d = dates[-n_show:]
    p = pnl_bt[-n_show:] / 1e6
    ax.bar(d, p, color=np.where(p < 0, "#94a3b8", "#cbd5e1"), width=1.0)
    cols = {"HS-500": C_GREY, "BRW-0.995": C_PURPLE, "EWMA-0.94": C_ORANGE, "FHS-GARCH": C_BLUE}
    for m, c in cols.items():
        v = -res[m]["VaR99"][-n_show:] / 1e6
        ax.plot(d, v, color=c, lw=1.2, label=f"-VaR99 {m}")
        exc = p < v
        ax.scatter(np.array(d)[exc], p[exc], color=c, s=14, zorder=5)
    ax.axvline(pd.Timestamp(ASOF_DATE), color="k", ls="--", lw=0.8)
    ax.set_ylabel("$mm")
    ax.set_title("1-day 99% VaR backtest, last 600 days (dots = exceptions; dashed = scenario start)")
    ax.legend(loc="lower left", ncol=2, fontsize=8)
    fig.tight_layout()
    return fig


def chart_evt(evt):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    exc = np.sort(evt["exc"])
    emp = 1 - np.arange(1, len(exc) + 1) / (len(exc) + 1)
    ax.semilogy(exc / 1e6, emp, "o", ms=3, color=C_GREY, label="Empirical exceedances")
    xs = np.linspace(0, exc.max() * 1.3, 200)
    ax.semilogy(xs / 1e6, stats.genpareto.sf(xs, evt["xi"], 0, evt["beta"]), color=C_RED, label=f"GPD fit  xi={evt['xi']:.2f}, beta=${evt['beta'] / 1e6:.1f}mm")
    ax.set_xlabel("Loss above threshold ($mm)")
    ax.set_ylabel("P(exceedance > x)")
    ax.set_title(f"EVT tail fit: daily losses over the last 1,000 trading days to {pd.Timestamp(ASOF_DATE):%d %b %Y}")
    ax.legend()
    fig.tight_layout()
    return fig


def chart_cvar(comp):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = {"TECH_EQ": "Tech equities", "BROAD_EQ": "Broad equities", "UST10Y": "10-year Treasury", "IG_OAS": "IG spread", "HY_OAS": "HY spread", "USD": "US dollar", "WTI": "WTI oil", "EQ_VOL": "Equity volatility"}
    s = comp.sort_values()
    ax.barh([names.get(k, k) for k in s.index], s.values / 1e6, color=[C_RED if v > 0 else C_GREEN for v in s.values])
    ax.set_xlabel("$mm contribution to 1-day 99% delta-normal VaR")
    ax.set_title(f"Euler component VaR by risk factor, as of {pd.Timestamp(ASOF_DATE):%d %b %Y}")
    fig.tight_layout()
    return fig


def chart_pfe(profiles):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, name in zip(axes.ravel(), COUNTERPARTIES):
        for label, c in (("base", C_BLUE), ("stressed", C_RED)):
            t, EE, PFE = profiles[(name, label)]
            ax.plot(t, PFE / 1e6, color=c, lw=1.3, label=f"PFE97.5 {label}")
            ax.plot(t, EE / 1e6, color=c, lw=1.0, ls="--", label=f"EE {label}")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("years")
    axes[0, 0].set_ylabel("$mm")
    axes[1, 0].set_ylabel("$mm")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Counterparty exposure profiles: base vs stressed (post-shock start, stressed vols)")
    fig.tight_layout()
    return fig


def chart_credit(l_g, l_t, l_c):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bins = np.linspace(min(l_g.min(), l_t.min()), max(np.quantile(l_t, 0.9999), l_c.max()), 160) / 1e6
    for L, c, lab in ((l_g, C_BLUE, "Gaussian copula (unconditional)"), (l_t, C_PURPLE, "t copula nu=6 (unconditional)"), (l_c, C_RED, "Conditional on scenario sector factors")):
        ax.hist(L / 1e6, bins=bins, density=True, histtype="step", lw=1.4, color=c, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("1-year credit loss incl. migration ($mm)")
    ax.set_title("Loan book loss distributions")
    ax.legend()
    fig.tight_layout()
    return fig


def chart_cet1(cap):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    labels = list(cap["bridge"].keys())
    vals = np.array(list(cap["bridge"].values()))
    start = cap["ratio_0"] * 100
    cum = np.concatenate([[start], start + np.cumsum(vals)])
    ax.bar(0, start, color=C_GREY, width=0.6)
    ax.text(0, start / 2, f"{start:.2f}%", ha="center", va="center", color="white", fontsize=8)
    for i, v in enumerate(vals, start=1):
        ax.bar(i, v, bottom=cum[i - 1], color=C_RED if v < 0 else C_GREEN, width=0.6)
        ax.text(i, max(cum[i - 1], cum[i]) + 0.15, f"{v:+.2f}", ha="center", fontsize=8)
    ax.bar(len(vals) + 1, cum[-1], color=C_GREY, width=0.6)
    ax.text(len(vals) + 1, cum[-1] / 2, f"{cum[-1]:.2f}%", ha="center", va="center", color="white", fontsize=8)
    ax.axhline(BANK["cet1_target"] * 100, color="k", ls="--", lw=0.8)
    ax.text(len(vals) + 1.4, BANK["cet1_target"] * 100 + 0.1, "target", fontsize=8, ha="right")
    ax.set_xticks(range(len(vals) + 2))
    ax.set_xticklabels(["Start"] + labels + ["End"], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("CET1 ratio (%)")
    ax.set_title("CET1 ratio bridge under the scenario (after tax)")
    fig.tight_layout()
    return fig


def chart_waterfall(items):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    labels, vals = list(items.keys()), np.array(list(items.values())) / 1e6
    cum = np.concatenate([[0], np.cumsum(vals)])
    for i, v in enumerate(vals):
        ax.bar(i, v, bottom=cum[i], color=C_RED if v < 0 else C_GREEN, width=0.6)
        small = abs(v) < 0.06 * abs(cum).max()
        ax.text(i, cum[i] + v / 2 if not small else min(cum[i], cum[i + 1]) - 0.03 * abs(cum).max(), f"{v:,.1f}" if small else f"{v:,.0f}", ha="center", va="center" if not small else "top", fontsize=8, color="black" if small else "white")
    ax.bar(len(vals), cum[-1], color="#111827", width=0.6)
    ax.text(len(vals), cum[-1] / 2, f"{cum[-1]:,.0f}", ha="center", va="center", color="white", fontsize=9)
    ax.set_xticks(range(len(vals) + 1))
    ax.set_xticklabels(labels + ["TOTAL"], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("$mm")
    ax.set_title(f"Integrated scenario impact: {SCENARIO['name']}")
    fig.tight_layout()
    return fig


# =============================================================================
# 12. MAIN
# =============================================================================
def rng_at(state):
    """A generator that replays the draws of a saved random state (common random numbers)."""
    g = np.random.default_rng()
    g.bit_generator.state = state
    return g


def report_rates(rt):
    """Print the interest-rate section ([13r]) from rates_engine.run_rates output."""
    say(f"\n[13r] INTEREST-RATE RISK on the real Treasury curve (as of {rt['asof'].date()})")
    say(f"    Nelson-Siegel-Svensson fit to 11 CMT par yields: RMSE {rt['nss_rmse_bp']:.2f}bp")
    say("    Par curve (actual vs fitted, %): " + ", ".join(f"{c.replace('DGS', '')} {rt['par0'][c] * 100:.2f}/{rt['nss_fit'][c] * 100:.2f}" for c in rt["par0"].index))
    pc, pl = rt["pca"], rt["plaus"]
    say(f"    PCA of daily curve changes ({pc['n_days']} days): level {pc['explained'][0]:.1%}, slope {pc['explained'][1]:.1%}, curvature {pc['explained'][2]:.1%}")
    say(f"    Scenario shift (Basel shapes: short {rt['s_amp'] * 1e4:.1f}bp, long {rt['l_amp'] * 1e4:.1f}bp): " + ", ".join(f"{t:g}y {v:+.0f}" for t, v in rt["shift_at"].items() if t >= 0.25))
    say(f"    Plausibility vs quarterly moves since 1990: Mahalanobis {pl['mahal']:.2f}, larger than {pl['pct']:.1%} of quarters; level {pl['level_sd']:+.1f} sd, slope {pl['slope_sd']:+.1f} sd; nearest analog: quarter from {pl['analog_date'].date()} (RMSE {pl['analog_rmse_bp']:.0f}bp)")
    say(f"    Diebold-Li VAR(1) on monthly factors since 1990: largest eigenvalue {rt['dl']['max_eig']:.3f} (stationary)")
    say(f"    AFS: DV01 {rt['afs_dv01_mm']:.2f}mm/bp; pay-fixed hedge {rt['hedge_N']:.2f}bn at {rt['hedge_K'] * 100:.2f}%; scenario loss {rt['afs_unhedged_loss'] * 1e3:,.0f}mm before hedge, {rt['afs_loss'] * 1e3:,.0f}mm after")
    say(f"    HTM: book {rt['htm_book']:.1f}bn; fair value today {rt['htm_pv0']:.2f}bn (unrealised loss {(rt['htm_book'] - rt['htm_pv0']) * 1e3:,.0f}mm), after scenario {rt['htm_pvs']:.2f}bn")
    say("    MBS (effective duration / convexity, today -> scenario; CPR):")
    for r_ in rt["mbs"].itertuples():
        say(f"        {r_.name:<28} price {r_.price0:6.1f}  dur {r_.dur0:4.2f} -> {r_.dur_s:4.2f}  conv {r_.conv0:6.1f} -> {r_.conv_s:6.1f}  CPR {r_.cpr0:.1%} -> {r_.cpr_s:.1%}")
    say(f"    EVE change in scenario: {rt['deve'] * 1e3:+,.0f}mm with behavioural deposits vs {rt['deve_static'] * 1e3:+,.0f}mm if deposits are treated as static")
    say("        by group ($mm): " + ", ".join(f"{k} {v * 1e3:+,.0f}" for k, v in rt["deve_by_grp"].items()))
    sh = rt["shocks"].copy()
    sh["deve_pct_cet1"] = sh["deve"] / (BANK["total_equity"] - BANK["cet1_deductions"]) * 100
    say("    Basel IRRBB standard shocks (USD: parallel 200, short 300, long 150bp):")
    say((sh * [1e3, 1e3, 1]).round(1).rename(columns={"deve": "dEVE_mm", "dnii_12m": "dNII_12m_mm", "deve_pct_cet1": "dEVE_%CET1"}).to_string())
    say(f"    NII by quarter ($mm), constant curve vs scenario path vs scenario with static deposits:")
    say(pd.DataFrame({"base": rt["nii_base"] * 1e3, "scenario": rt["nii_scen"] * 1e3, "scenario_static_deposits": rt["nii_scen_static"] * 1e3, "overnight_%": rt["idx_scen"][1:] * 100}, index=[f"Q{q}" for q in range(1, 10)]).round(1).T.to_string())
    e = rt["dnii_mc"] * 1e3
    v = rt["deve_mc"] * 1e3
    say(f"    Monte Carlo (Diebold-Li, residual bootstrap, {len(e):,} paths): 12m NII change p1 {np.percentile(e, 1):+.0f}mm, p5 {np.percentile(e, 5):+.0f}mm, median {np.median(e):+.0f}mm; scenario {(rt['nii_scen'][:4] - rt['nii_base'][:4]).sum() * 1e3:+.0f}mm")
    say(f"        3-month EVE change p1 {np.percentile(v, 1):+,.0f}mm, p5 {np.percentile(v, 5):+,.0f}mm; scenario {rt['deve'] * 1e3:+,.0f}mm (key-rate linear {rt['deve_lin_scen'] * 1e3:+,.0f}mm)")
    say("    Key-rate durations ($mm per +1bp):")
    say((rt["krd"]).round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="fewer simulations")
    args, _ = ap.parse_known_args()
    n_mc = 30_000 if args.fast else 100_000
    n_cp = 2_000 if args.fast else 5_000
    n_cr = 20_000 if args.fast else 50_000

    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    figs = []

    say("=" * 92)
    say(f" INTEGRATED MARKET + CREDIT STRESS TEST   |   Scenario: {SCENARIO['name']}")
    say(f" Markets: real US data if data/market is present; institution: synthetic (seed {SEED})  |  $ in millions")
    say("=" * 92)
    say("Scenario narrative:")
    for s in SCENARIO["narrative"]:
        say("  - " + s)
    say("Scenario factor shocks (cumulative, 1 quarter):")
    for f, u, v in zip(FACTORS, F_UNIT, SCENARIO["shocks"]):
        shown = f"{np.expm1(v) * 100:+.1f}%" if u == "log-ret" else f"{v:+.0f} {u}"
        say(f"    {f:<9} {shown}")

    # ---- 1. History -------------------------------------------------------------------
    levels, changes, reg = build_history(rng)
    levels.to_csv(OUT / "market_levels.csv")
    dX = changes.values
    figs.append(("history", chart_history(levels, reg)))
    say(f"\n[1] {DATA_MODE.upper()} market history to {ASOF_DATE}: {N_CALM} days, {reg[:N_CALM].mean() * 100:.1f}% in stress regime pre-as-of; scenario embedded over final {N_STRESS} days.")
    stats_tbl = pd.DataFrame({"daily_sd": changes.iloc[:N_CALM].std(), "skew": changes.iloc[:N_CALM].skew(), "excess_kurt": changes.iloc[:N_CALM].kurt()})
    say("    Pre-stress factor moments (daily changes):")
    say(stats_tbl.round(3).to_string())

    # ---- 1b. Market -> credit link --------------------------------------------------------
    scm = sector_credit_model(changes, rng)
    z_scn, x_std, z_band = scenario_sector_z(scm)
    z_by_sector = dict(zip(SECTORS, z_scn))
    say(f"\n[1b] MARKET -> CREDIT LINK: OLS of {scm['n']} monthly sector credit-factor moves on the 8 market factors")
    say("     Scenario in standardised units (annual sd): " + ", ".join(f"{f} {v:+.1f}" for f, v in zip(FACTORS, x_std)))
    top = []
    for s_, name in enumerate(SECTORS):
        o = np.argsort(-np.abs(scm["tstat"][:, s_]))[:2]
        top.append(dict(sector=name, R2=scm["r2"][s_], main_drivers=", ".join(f"{FACTORS[i]} {scm['B'][i, s_]:+.2f} (t={scm['tstat'][i, s_]:.1f})" for i in o), scenario_z=z_scn[s_], z_90pct_band=f"[{z_scn[s_] - z_band[s_]:+.2f}, {z_scn[s_] + z_band[s_]:+.2f}]"))
    say(pd.DataFrame(top).round(2).to_string(index=False))
    say("     Sector shocks are now OUTPUTS of the market scenario (fitted values), not inputs.")

    # ---- 2. Book & P&L ----------------------------------------------------------------
    book = TradingBook(put_vol0=ASOF_LEVEL[7] / 100 + 0.03)  # implied vol = current VIX + 90%-strike skew
    CP_BASE_STATE["oil"] = float(ASOF_LEVEL[6])
    pnl = book.pnl(dX)
    pnl_pre = pnl[:N_CALM]
    w = book.sensitivities()
    say("\n[2] Trading book sensitivities ($ per unit factor move, incl. option delta/vega):")
    for f, u, v in zip(FACTORS, F_UNIT, w):
        v_, unit = (v * 0.01, "per +1%") if u == "log-ret" else (v, f"per +1 {u}")
        say(f"    {f:<9} {v_ / 1e6:>10,.3f} $mm {unit}")

    # ---- 3. Market risk as-of ---------------------------------------------------------
    say("\n[3] MARKET RISK as-of (window = last 500 days pre-stress; 1-day horizon unless stated)")
    win = pnl_pre[-500:]
    Xwin = dX[N_CALM - 500 : N_CALM]
    hs99, hs975, hs_es = hs_var_es(win)
    brw99, brw975, brw_es = brw_var_es(win)
    cf99, sk, ku = cornish_fisher_var(win)
    Sigma = ewma_cov(Xwin, 0.97)
    sp = np.sqrt(w @ Sigma @ w)
    dn99 = Z99 * sp
    comp = pd.Series(w * (Sigma @ w) / sp * Z99, index=FACTORS)
    gp = garch_fit(pnl_pre[-1000:])
    fhs99, fhs975, fhs_es, sig_next = fhs_var_es(pnl_pre[-1000:], gp)
    evt = evt_pot(pnl_pre[-1000:])
    R, nu, margins, lls = fit_t_copula(Xwin)
    mc_pnl, _ = mc_tcopula_pnl(book, R, nu, margins, rng, n_mc, horizon=10)
    mc99, mc975, mc_es = hs_var_es(mc_pnl)
    # stressed VaR window search
    svar, svar_end = 0, 0
    for e in range(250, N_CALM, 5):
        v = np.quantile(-pnl_pre[e - 250 : e], 0.99)
        if v > svar:
            svar, svar_end = v, e
    lc_n, lc_s = liquidity_cost(False), liquidity_cost(True)
    mr = pd.DataFrame(
        [
            ["Historical simulation (500d)", hs99, hs975, hs_es],
            ["Age-weighted HS (BRW, 0.995)", brw99, brw975, brw_es],
            ["Delta-normal (EWMA 0.97 cov)", dn99, Z975 * sp, sp * stats.norm.pdf(Z975) / 0.025],
            [f"Cornish-Fisher (skew {sk:.2f}, xkurt {ku:.2f})", cf99, np.nan, np.nan],
            [f"FHS-GARCH (a={gp[1]:.3f}, b={gp[2]:.3f})", fhs99, fhs975, fhs_es],
            [f"EVT-POT GPD (xi={evt['xi']:.2f}, 1000d)", evt["VaR99"], evt["VaR975"], evt["ES975"]],
            [f"t-copula MC 10-day (nu={nu}, {n_mc:,} sims)", mc99, mc975, mc_es],
            ["Stressed VaR (worst 250d window)", svar, np.nan, np.nan],
        ],
        columns=["method", "VaR99", "VaR97.5", "ES97.5"],
    )
    say(mr.assign(**{c: mr[c] / 1e6 for c in ["VaR99", "VaR97.5", "ES97.5"]}).round(1).to_string(index=False))
    say(f"    Stressed-VaR window ends {changes.index[svar_end - 1].date()}; t-copula profile log-lik by nu: " + ", ".join(f"{k_}:{v:.0f}" for k_, v in lls.items()))
    say(f"    10-day scaled HS VaR (sqrt-time) = {mm(hs99 * np.sqrt(10))} vs t-copula MC 10-day = {mm(mc99)}")
    say(f"    Liquidity-adjusted VaR (Bangia): HS VaR99 {mm(hs99)} + exit cost normal {mm(sum(lc_n.values()))} = {mm(hs99 + sum(lc_n.values()))};  stressed spreads exit cost {mm(sum(lc_s.values()))}")
    say("    Euler component VaR (sums to delta-normal VaR):")
    for f, v in comp.sort_values(ascending=False).items():
        say(f"      {f:<9} {mm(v):>8}  ({v / dn99 * 100:5.1f}%)")
    figs.append(("component_var", chart_cvar(comp)))
    figs.append(("evt_tail", chart_evt(evt)))

    # ---- 4. Backtesting ---------------------------------------------------------------
    say("\n[4] BACKTESTING (rolling, out-of-sample; static book; 99% VaR and 97.5% ES)")
    idx, res = rolling_backtest(pnl, start=500, garch_win=500)
    pnl_bt = pnl[idx]
    n_bt = len(idx)
    bt = pd.concat([summarize_backtest(pnl_bt, res, "full OOS", slice(None)), summarize_backtest(pnl_bt, res, "last 250 pre-stress", slice(n_bt - N_STRESS - 250, n_bt - N_STRESS)), summarize_backtest(pnl_bt, res, "stress quarter", slice(n_bt - N_STRESS, None))])
    bt.to_csv(OUT / "backtest_summary.csv", index=False)
    show = bt.copy()
    for c in ["kupiec_p", "christoffersen_p", "cond_cov_p"]:
        show[c] = show[c].map(lambda v: f"{v:.3f}")
    show["AS_Z2"] = show["AS_Z2"].round(2)
    show["lopez"] = show["lopez"].round(4)
    show["avg_VaR99_mm"] = show["avg_VaR99_mm"].round(1)
    say(show.to_string(index=False))
    say("    Reading: Kupiec = right number of exceptions; Christoffersen = exceptions not clustered;\n    traffic light = exceptions in trailing 250d (0-4 green, 5-9 yellow, 10+ red); AS Z2 < -0.70 = ES too low.")
    full = bt[bt.window == "full OOS"].set_index("model")
    sq = bt[bt.window == "stress quarter"].set_index("model")
    best = full["lopez"].idxmin()
    say(f"    Best full-sample model by Lopez loss: {best} (cond. coverage p={full.loc[best, 'cond_cov_p']:.3f}). In the stress quarter exceptions were " + ", ".join(f"{m} {int(sq.loc[m, 'exceptions'])}" for m in MODELS) + f" vs {sq['expected'].iloc[0]} expected.")
    dates_bt = changes.index[idx]
    figs.append(("var_backtest", chart_backtest(dates_bt, pnl_bt, res)))
    pd.DataFrame({"date": dates_bt, "pnl": pnl_bt, **{f"VaR99_{m}": res[m]["VaR99"] for m in MODELS}}).to_csv(OUT / "var_backtest_series.csv", index=False)

    # ---- 5. Scenario on trading book --------------------------------------------------
    comps = {k_: v[0] for k_, v in book.components(SCENARIO["shocks"], N_STRESS).items()}
    trading_loss = sum(comps.values())
    say(f"\n[5] SCENARIO P&L - TRADING BOOK (full revaluation, {N_STRESS}-day horizon)")
    for k_, v in sorted(comps.items(), key=lambda kv: kv[1]):
        say(f"    {k_:<18} {mm(v):>9}")
    say(f"    {'TOTAL':<18} {mm(trading_loss):>9}   = {abs(trading_loss) / hs99:.1f}x 1-day HS VaR99, {abs(trading_loss) / svar:.1f}x stressed VaR")
    realized = pnl[N_CALM:].sum()
    say(f"    (Sum of daily P&L along the embedded synthetic path: {mm(realized)} - path-dependence of the short-put gamma explains the gap)")

    # ---- 5b. Transaction costs ------------------------------------------------------------
    tc_full = tcost_positions(book, changes, reg, 1.0)
    tc_half = tcost_positions(book, changes, reg, 0.5)
    hedge_tc = put_hedge_cost(book, levels)
    say("\n[5b] TRANSACTION COSTS: exit each position in full, calm vs stressed liquidity ($mm; days at 20% of ADV)")
    say(tc_full.round(2).to_string(index=False))
    say(f"    Totals: calm {tc_full.calm_mm.sum():.1f} vs stressed {tc_full.stress_mm.sum():.1f} ({tc_full.stress_mm.sum() / tc_full.calm_mm.sum():.1f}x). Delta-hedging the sold puts along the scenario path trades {hedge_tc['notional_traded_mm']:,.0f}mm of futures: cost {hedge_tc['calm_mm']:.1f} calm vs {hedge_tc['stress_mm']:.1f} stressed")
    tc_item = -(tc_half.stress_mm.sum() + hedge_tc["stress_mm"]) * 1e6

    # ---- 6. Counterparty credit risk --------------------------------------------------
    say(f"\n[6] COUNTERPARTY CREDIT RISK ({n_cp:,} paths, weekly grid, 2y; CSA with MPOR=10bd)")
    cp_rng_state = rng.bit_generator.state  # saved so the residual-risk rerun uses the same market paths
    cp_df, profiles = run_counterparty(rng, n_cp, z_by_sector)
    cp_df.to_csv(OUT / "counterparty_metrics.csv", index=False)
    cols = ["counterparty", "base_EPE_mm", "base_PeakPFE_mm", "base_CVA_noWWR_mm", "base_CVA_mm", "stressed_CDS_bp", "stressed_MtM0_mm", "stressed_EPE_mm", "stressed_PFE_at_MPOR_mm", "stressed_CVA_mm"]
    say(cp_df[cols].round(1).to_string(index=False))
    st = cp_stress_state()
    say(f"    Stressed CDS derived from base CDS via Vasicek conditional PD at each counterparty's sector factor (rho={CP_ASSET_CORR}); post-shock state derived from scenario: tech {st['tech']:.2f}, loan index {st['loan']:.3f}, oil {st['oil']:.1f}, EURUSD {st['fx']:.3f}, short rate {st['r'] * 100:.2f}%")
    cva_base, cva_str = cp_df["base_CVA_mm"].sum() * 1e6, cp_df["stressed_CVA_mm"].sum() * 1e6
    wwr_add = (cp_df["stressed_CVA_mm"] - cp_df["stressed_CVA_noWWR_mm"]).sum() * 1e6
    say(f"    Total CVA base {mm(cva_base)} -> stressed {mm(cva_str)}  (CVA P&L {mm(cva_base - cva_str)}; WWR effect on stressed CVA {mm(wwr_add)}: post-shock exposure is front-loaded, so WWR mainly\n    bites in the base case - see ratios below)")
    j = cp_df["stressed_PFE_at_MPOR_mm"].idxmax()
    jtd_name = cp_df.loc[j, "counterparty"]
    jtd = cp_df.loc[j, "stressed_PFE_at_MPOR_mm"] * 1e6 * (1 - CP_R)
    say("    WWR ratio (CVA with / without wrong-way risk), base: " + ", ".join(f"{r.counterparty.split()[0]} {r.base_WWR_ratio:.2f}x" for r in cp_df.itertuples() if r.base_WWR_ratio != 1.0))
    say(f"    Largest gap risk: {jtd_name}: PFE97.5 within MPOR {mm(jtd / (1 - CP_R))} -> jump-to-default loss {mm(jtd)} at 40% recovery")
    figs.append(("pfe_profiles", chart_pfe(profiles)))

    # ---- 7. Merton ---------------------------------------------------------------------
    say("\n[7] MERTON STRUCTURAL MODEL (1y, D = default point)")
    mer = []
    for name, base, strs in (("Vertex SaaS Holdings", (4.0e9, 0.45, 6.5e9), (1.8e9, 0.85, 6.5e9)), ("Permian Basin Energy", (9.0e9, 0.38, 7.0e9), (5.85e9, 0.60, 7.0e9))):
        b_, s_ = merton(*base), merton(*strs)
        mer.append(dict(name=name, DD_base=b_["DD"], PD_base_bp=b_["PD"] * 1e4, DD_stress=s_["DD"], PD_stress_bp=s_["PD"] * 1e4, asset_vol_base=b_["sigV"], asset_vol_stress=s_["sigV"]))
    say(pd.DataFrame(mer).round(3).to_string(index=False))

    # ---- 8. Loan book -----------------------------------------------------------------
    lb = build_loan_book(rng)
    total_ead = (lb["drawn"] + 0.6 * lb["undrawn"]).sum()
    say(f"\n[8] LOAN BOOK: {len(lb)} obligors, EAD {mm(total_ead)}; CreditMetrics migration + default, {n_cr:,} sims")
    cr_state_g = rng.bit_generator.state  # saved for the residual-risk rerun (same draws, smaller book)
    l_g, d_g, sl_g = simulate_credit_losses(lb, rng, n_cr, "gauss")
    l_t, d_t, _ = simulate_credit_losses(lb, rng, n_cr, "t", nu=6)
    cr_state_c = rng.bit_generator.state
    l_c, d_c, sl_c = simulate_credit_losses(lb, rng, n_cr, "gauss", z_fixed=z_scn, ccf=BANK["stress_ccf"], ccf_default=0.95)
    el_v, ul_v = vasicek_asrf(lb)
    rows = []
    for lab, L, D in (("Gaussian copula", l_g, d_g), ("t copula (nu=6)", l_t, d_t), ("Scenario-conditional", l_c, d_c)):
        v999, es999 = var_es(L, 0.999)
        v99, es99 = var_es(L, 0.99)
        rows.append(dict(model=lab, EL=L.mean() / 1e6, VaR99=v99 / 1e6, VaR999=v999 / 1e6, ES99=es99 / 1e6, UL999=(v999 - L.mean()) / 1e6, avg_defaults=D.mean()))
    cr = pd.DataFrame(rows)
    say(cr.round(1).to_string(index=False))
    say(f"    Vasicek ASRF (default-only, single factor, infinitely granular): EL {mm(el_v)}, UL99.9 {mm(ul_v)}")
    v999g = np.quantile(l_g, 0.999)
    tail = l_g >= np.quantile(l_g, 0.99)
    es_alloc = pd.Series(sl_g[tail].mean(0), index=SECTORS)
    cond_alloc = pd.Series(sl_c.mean(0) - sl_g.mean(0), index=SECTORS)
    sec_pd = []
    for s, sname in enumerate(SECTORS):
        m = lb["sector"] == s
        sec_pd.append(dict(sector=sname, n=int(m.sum()), base_PD_bp=lb.loc[m, "pd"].mean() * 1e4, stressed_PD_bp=conditional_pd(lb.loc[m, "pd"], lb.loc[m, "rho"], z_scn[s]).mean() * 1e4, ES99_contrib_mm=es_alloc[sname] / 1e6, scenario_incr_loss_mm=cond_alloc[sname] / 1e6))
    sec_df = pd.DataFrame(sec_pd)
    sec_df["PD_multiple"] = sec_df["stressed_PD_bp"] / sec_df["base_PD_bp"]
    say("    Sector view: Vasicek conditional PDs under scenario + Euler ES99 allocation:")
    say(sec_df.round(1).to_string(index=False))
    mahal_z = np.sqrt(z_scn @ np.linalg.solve(sector_corr(), z_scn))
    say(f"    Plausibility of sector-factor scenario: Mahalanobis distance {mahal_z:.2f} (chi2_8 tail prob {stats.chi2.sf(mahal_z ** 2, 8):.4f})")
    lb.to_csv(OUT / "loan_book.csv", index=False)
    figs.append(("credit_loss", chart_credit(l_g, l_t, l_c)))

    # ---- 9. PD backtest ---------------------------------------------------------------
    say("\n[9] PD MODEL BACKTEST (10y synthetic cohort history, 3,000 obligors/yr)")
    pdbt, hl, hl_p, auc = pd_backtest(rng)
    say(pdbt.assign(model_PD=pdbt.model_PD.map(lambda v: f"{v:.4f}"), observed_DR=pdbt.observed_DR.map(lambda v: f"{v:.4f}"), binomial_p=pdbt.binomial_p.map(lambda v: f"{v:.3f}"), jeffreys_p=pdbt.jeffreys_p.map(lambda v: f"{v:.3f}"), corr_adj_p=pdbt.corr_adj_p.map(lambda v: f"{v:.3f}")).to_string(index=False))
    say(f"    Hosmer-Lemeshow chi2 = {hl:.1f} (p = {hl_p:.4f});  AUROC = {auc:.3f}, Gini = {2 * auc - 1:.3f}")
    say("    Binomial/Jeffreys assume independent defaults and over-reject in a bad year; the correlation-\n    adjusted Monte Carlo test (Vasicek rho=0.15) is the one to act on.")
    pdbt.to_csv(OUT / "pd_backtest.csv", index=False)

    # ---- 10. Integration --------------------------------------------------------------
    say("\n[10] RISK INTEGRATION (1-year economic-capital view)")
    mkt_1y = -mc_pnl * 5.0  # 10-day losses scaled by sqrt(25) -> 1y (static-book simplification)
    cr_1y = l_g - l_g.mean()  # unexpected credit loss
    agg = []
    sa_v, _ = var_es(mkt_1y, 0.999)
    sb_v, _ = var_es(cr_1y, 0.999)
    for lab, rho_, cop in (("Gaussian copula rho=0.5", 0.5, "gauss"), ("Gaussian copula rho=0.8", 0.8, "gauss"), ("t copula rho=0.5 nu=4", 0.5, "t")):
        tot = aggregate(mkt_1y, cr_1y, rng, rho_, copula=cop)
        v, es = var_es(tot, 0.999)
        agg.append(dict(method=lab, VaR999=v / 1e6, ES999=es / 1e6, diversification_pct=(1 - v / (sa_v + sb_v)) * 100))
    agg.append(dict(method="Simple sum (no diversification)", VaR999=(sa_v + sb_v) / 1e6, ES999=np.nan, diversification_pct=0.0))
    say(f"    Standalone 99.9%: market {mm(sa_v)}, credit {mm(sb_v)}")
    say("    (a) ASSUMED dependence - copula on separately simulated losses:")
    say(pd.DataFrame(agg).round(1).to_string(index=False))
    n_joint = n_cr
    mk_j, cr_j, _ = joint_simulation(book, lb, scm, changes, rng, n_joint)
    crj_u = cr_j - cr_j.mean()
    mv, _ = var_es(mk_j, 0.999)
    cv, _ = var_es(crj_u, 0.999)
    tv, tes = var_es(mk_j + crj_u, 0.999)
    rho_p = np.corrcoef(mk_j, cr_j)[0, 1]
    rho_s = stats.spearmanr(mk_j, cr_j)[0]
    q_m, q_c = np.quantile(mk_j, 0.99), np.quantile(cr_j, 0.99)
    tail_dep = np.mean(cr_j[mk_j >= q_m] >= q_c)
    joint = dict(mkt_var=mv, cr_var=cv, total_var=tv, total_es=tes, rho_pearson=rho_p, rho_spearman=rho_s, tail_dep=tail_dep, divers=(1 - tv / (mv + cv)) * 100)
    say(f"    (b) ESTIMATED dependence - ONE joint simulation ({n_joint:,} draws; same market draws drive trading P&L and sector credit factors):")
    say(f"        market {mm(mv)} + credit {mm(cv)} standalone -> combined 99.9% VaR {mm(tv)} (ES {mm(tes)}); diversification {joint['divers']:.1f}%")
    say(f"        implied market/credit loss correlation: Pearson {rho_p:.2f}, Spearman {rho_s:.2f}; P(credit loss in worst 1% | market loss in worst 1%) = {tail_dep:.2f} (independence = 0.01)")

    # ---- 11. Integrated scenario waterfall --------------------------------------------
    incr_credit = -(l_c.mean() - l_g.mean())
    items = {"Trading book (full reval)": trading_loss, "CVA mark-to-market": cva_base - cva_str, f"JTD overlay: {jtd_name.split()[0]}": -jtd, "Loan book incr. expected loss": incr_credit, "Transaction costs (de-risk 50%, re-hedge)": tc_item}
    total = sum(items.values())
    say(f"\n[11] INTEGRATED SCENARIO IMPACT - {SCENARIO['name']}")
    for k_, v in items.items():
        say(f"    {k_:<36} {mm(v):>9}")
    say(f"    {'TOTAL':<36} {mm(total):>9}")
    say(f"    Loan book scenario 99th percentile loss: {mm(np.quantile(l_c, 0.99))} (vs unconditional EL {mm(l_g.mean())})")
    figs.append(("scenario_waterfall", chart_waterfall(items)))

    # ---- 13. The institution: ALM, liquidity, capital --------------------------------------
    rates = None
    if RE is not None and CURVE_FILE.exists():
        loan_spread = float(np.average(SPREAD_BY_RATING[lb["rating"].values], weights=lb["drawn"])) / 1e4
        rates = RE.run_rates(CURVE_FILE, r0=CP_BASE_STATE["r"], short_bp=SCENARIO["short_rate_bp"], long_bp=SCENARIO["shocks"][2], ig_bp=SCENARIO["shocks"][3], loan_drawn_bn=lb["drawn"].sum() / 1e9, loan_spread=loan_spread, hedge_ratio=BANK["afs_hedged"], rng=rng, n_mc=1000 if args.fast else 4000, real_start=REAL_START)
        report_rates(rates)
    alm = bank_alm(lb, rates)
    cap = bank_capital(alm, items, rates)
    say(f"\n[13] THE INSTITUTION - {BANK['name']} ($bn)")
    say(f"    Total assets {alm['total_assets']:.1f}; equity {BANK['total_equity']:.1f}; CET1 {cap['cet1_0']:.2f}; RWA {cap['rwa_0']:.1f}; CET1 ratio {cap['ratio_0'] * 100:.2f}% (management target {BANK['cet1_target'] * 100:.0f}%)")
    bs = pd.DataFrame([(k, v[0]) for k, v in alm["assets"].items()], columns=["asset", "$bn"])
    bl = pd.DataFrame([(k, v[0]) for k, v in alm["liabilities"].items()] + [("Equity", BANK["total_equity"])], columns=["liability / equity", "$bn"])
    say(pd.concat([bs, bl], axis=1).round(2).fillna("").to_string(index=False))
    say(f"    ALM: 12m repricing gap {alm['gap_12m']:+.1f}bn -> NII {alm['dnii_q'] * 1e3:+.0f}mm/quarter on +{SCENARIO['short_rate_bp']:.0f}bp; deposit flight replacement cost {alm['funding_cost_q'] * 1e3:.0f}mm/quarter")
    say(f"         AFS mark-to-market through OCI {-alm['afs_loss'] * 1e3:,.0f}mm; HTM unrealised loss (memo, not in CET1) {-alm['htm_unreal'] * 1e3:,.0f}mm; banking-book EVE change {alm['deve'] * 1e3:+,.0f}mm")
    say(f"    LIQUIDITY (30-day stress): outflows {alm['out_total']:.1f}bn, inflows {alm['inflow']:.1f}bn, liquid assets {alm['hqla_pre']:.1f} -> {alm['hqla_post']:.1f}bn; coverage {alm['coverage_pre']:.2f}x -> {alm['coverage_post']:.2f}x; survival ~{alm['survival_days']:.0f} days")
    for k_, v in sorted(alm["outflows"].items(), key=lambda kv: -kv[1]):
        say(f"        {k_:<36} {v:5.2f}bn")
    say(f"    CAPITAL: stressed quarterly pre-provision earnings {cap['ppnr'] * 1e3:,.0f}mm; CET1 {cap['cet1_0']:.2f} -> {cap['cet1_1']:.2f}bn; ratio {cap['ratio_0'] * 100:.2f}% -> {cap['ratio_1'] * 100:.2f}% (RWA +{BANK['rwa_inflation'] * 100:.0f}%)")
    for k_, v in cap["bridge"].items():
        say(f"        {k_:<36} {v:+.2f} pp")
    say(f"    Headroom to {BANK['cet1_target'] * 100:.0f}% target after stress: {cap['headroom'] * 1e3:+,.0f}mm CET1; capital-implied pre-tax stress-loss capacity {cap['capacity_pre_tax'] * 1e3:,.0f}mm (vs scenario losses {-sum(items.values()) / 1e6 + alm['afs_loss'] * 1e3:,.0f}mm incl. AFS)")
    figs.append(("cet1_bridge", chart_cet1(cap)))

    # ---- 13b. Management actions: act now vs act after the shock (net of transaction costs) ----------
    tax, rwa1 = BANK["tax"], cap["rwa_1"]
    pp = lambda usd: usd / 1e9 * (1 - tax) / rwa1 * 100  # $ pre-tax -> CET1 points after tax
    afs_a = BANK["assets"]["AFS securities (UST/agency)"]
    if rates is not None:
        dv01_add = rates["afs_dv01_mm"] * 1e6 * (0.60 - BANK["afs_hedged"])  # $ per bp
        hedge_add_benefit = rates["afs_hedge_gain"] * 1e9 * (0.60 / BANK["afs_hedged"] - 1)
    else:
        dv01_add = afs_a[0] * 1e9 * afs_a[2] * 1e-4 * (0.60 - BANK["afs_hedged"])
        hedge_add_benefit = dv01_add * SCENARIO["shocks"][2]
    sw_ = sec_df.set_index("sector")
    foc = ["Software/Tech", "Private Credit/BDC"]
    loan_q = 0.30 * lb.loc[lb["sector_name"].isin(foc), "drawn"].sum()
    loan_benefit = 0.30 * sw_.loc[foc, "scenario_incr_loss_mm"].sum() * 1e6
    hcp = COUNTERPARTIES["Helix Macro Fund"]
    hrow = cp_df.set_index("counterparty").loc["Helix Macro Fund"]
    # Helix margin action: rerun the exposure simulation on the same market paths, 20% initial margin and zero threshold
    hx_name = "Helix Macro Fund"
    hx_old = dict(COUNTERPARTIES[hx_name])
    try:
        COUNTERPARTIES[hx_name].update(im=0.20 * 800e6, th=0.0)
        cp_mit, _ = run_counterparty(rng_at(cp_rng_state), n_cp, z_by_sector)
    finally:
        COUNTERPARTIES[hx_name].clear()
        COUNTERPARTIES[hx_name].update(hx_old)
    hx_before = cp_df.set_index("counterparty").loc[hx_name, "stressed_PFE_at_MPOR_mm"] * (1 - CP_R)
    hx_after = cp_mit.set_index("counterparty").loc[hx_name, "stressed_PFE_at_MPOR_mm"] * (1 - CP_R)
    helix_benefit = (hx_before - hx_after) * 1e6
    tech_q = 0.25 * TC_POSITIONS["Tech equity"][0]
    tech_tc = tc_full.set_index("position").loc["Tech equity"]
    k80 = 80.0
    p80_now = book.put_qty * 0.5 * bs_put(book.spot0, k80, book.put_T, book.r, book.put_vol0 - 0.02)
    S_s = book.spot0 * np.exp(SCENARIO["shocks"][1])
    p80_stress = book.put_qty * 0.5 * bs_put(S_s, k80, book.put_T, book.r, book.put_vol0 - 0.02 + SCENARIO["shocks"][7] / 100)
    p80_end = book.put_qty * 0.5 * bs_put(S_s, k80, book.put_T - N_STRESS / 252, book.r, book.put_vol0 - 0.02 + SCENARIO["shocks"][7] / 100)
    eq_benefit_now = 0.25 * -comps["Tech equity"] + (p80_end - p80_now)
    acts_rows = [
        dict(action="Raise AFS rate hedge 35% -> 60%", owner="Treasurer", benefit_now=hedge_add_benefit, cost_now=dv01_add * TC_SWAP_HALF_SPREAD_BP[0], benefit_stress=0.0, cost_stress=dv01_add * TC_SWAP_HALF_SPREAD_BP[1], why="A hedge added after yields rise protects nothing already lost"),
        dict(action="Cut Software/Tech and Private Credit loans 30%", owner="Chief Credit Officer", benefit_now=loan_benefit, cost_now=loan_q * TC_LOAN_CONCESSION[0], benefit_stress=loan_benefit * TC_LOAN_SALEABLE_STRESS, cost_stress=loan_q * TC_LOAN_SALEABLE_STRESS * TC_LOAN_CONCESSION[1], why="Buyers step back; only half can be sold, at a 6-point discount"),
        dict(action="Helix and similar: 20% margin, zero threshold", owner="Head of Prime Services", benefit_now=helix_benefit, cost_now=0.0, benefit_stress=0.5 * helix_benefit, cost_stress=0.0, why="A margin call in a falling market speeds the client's default"),
        dict(action="Cut tech inventory 25%; buy 80% puts on half the notional", owner="Head of Equities", benefit_now=eq_benefit_now, cost_now=tech_tc.calm_mm * 0.25 * 1e6, benefit_stress=(p80_end - p80_stress), cost_stress=tech_tc.stress_mm * 0.25 * 1e6, why="Selling after the fall locks in the loss; protection costs far more"),
    ]
    acts_df = pd.DataFrame(acts_rows)
    bb = BANK["planned_buyback_q"] * 2 * 1e9
    acts_df.loc[len(acts_df)] = dict(action="Pause share buybacks for two quarters", owner="CFO / Board", benefit_now=bb / (1 - tax), cost_now=0.0, benefit_stress=bb / (1 - tax), cost_stress=0.0, why="The one lever that still works after the shock; it is retained capital, not a trade")
    acts_df["net_now_pp"] = [pp(r.benefit_now - r.cost_now) for r in acts_df.itertuples()]
    acts_df["net_stress_pp"] = [pp(r.benefit_stress - r.cost_stress) for r in acts_df.itertuples()]
    for c_ in ("benefit_now", "cost_now", "benefit_stress", "cost_stress"):
        acts_df[c_ + "_mm"] = acts_df[c_] / 1e6
    say("\n[13b] MANAGEMENT ACTIONS: net CET1 gain if taken now vs after the shock (after transaction costs and tax)")
    say(acts_df[["action", "benefit_now_mm", "cost_now_mm", "net_now_pp", "benefit_stress_mm", "cost_stress_mm", "net_stress_pp"]].round(2).to_string(index=False))
    say(f"    Ratio after actions: {cap['ratio_1'] * 100 + acts_df.net_now_pp.sum():.2f}% if taken now vs {cap['ratio_1'] * 100 + acts_df.net_stress_pp.sum():.2f}% if taken after the shock")

    # ---- 13c. Loopholes: assumptions that hold in normal markets but fail in stress -------------
    long_mkt = load_market_long() if DATA_MODE == "real" else None
    episodes = historical_episodes(long_mkt) if long_mkt is not None else None
    rel = rolling_relationships(long_mkt) if long_mkt is not None else None
    # stock-bond relationship: yield change (bp) per 1% equity move, before 2021 vs since 2022 (real data)
    beta_pre = beta_post = np.nan
    if long_mkt is not None:
        d_ = long_mkt[["NASDAQCOM", "DGS10"]].dropna()
        r_ = pd.DataFrame({"eqr": np.log(d_.NASDAQCOM).diff() * 100, "dy": d_.DGS10.diff() * 100}).dropna()
        a_, b_ = r_.loc["2000":"2020"], r_.loc["2022":]
        beta_pre = np.cov(a_["eqr"], a_["dy"])[0, 1] / a_["eqr"].var()
        beta_post = np.cov(b_["eqr"], b_["dy"])[0, 1] / b_["eqr"].var()
    eq_move = np.expm1(SCENARIO["shocks"][0]) * 100
    ust_assumed = beta_pre * eq_move  # bp: what the old relationship implies
    ust_hedge_gap = book.dv01 * (SCENARIO["shocks"][2] - ust_assumed)  # $ swing vs the assumed hedge
    t_ = BANK["tax"]
    cpp = lambda usd: -usd / 1e9 * (1 - t_) / rwa1 * 100
    b_mask = lb["rating"] == 5
    brow = pdbt.set_index("grade").loc["B"]
    mult_b = brow["observed_DR"] / brow["model_PD"]
    ead_b = (lb["drawn"] + BANK["stress_ccf"] * lb["undrawn"])[b_mask]
    zb = z_scn[lb.loc[b_mask, "sector"].values]
    cpd_now = conditional_pd(lb.loc[b_mask, "pd"].values, lb.loc[b_mask, "rho"].values, zb)
    cpd_obs = conditional_pd(np.minimum(lb.loc[b_mask, "pd"].values * mult_b, 0.5), lb.loc[b_mask, "rho"].values, zb)
    b_extra = float((ead_b * lb.loc[b_mask, "lgd"] * (cpd_obs - cpd_now)).sum())
    tail_extra = float(np.quantile(l_c, 0.99) - l_c.mean())
    fast_out = alm["liabilities"]["Uninsured & operational deposits"][0] * (BANK["run_off_fast"] - BANK["liabilities"]["Uninsured & operational deposits"][3])
    liq_extra = fast_out + BANK["ccp_im_posted"] + BANK["downgrade_collateral"]
    cov_fail = alm["hqla_post"] / (alm["net_out"] + liq_extra)
    joint_div, assumed_div = joint["divers"], agg[0]["diversification_pct"]
    htm_full_loss = (rates["htm_book"] - rates["htm_pvs"]) if rates is not None else alm["htm_unreal"]
    dep_nii_gap = float((rates["nii_scen_static"][:4] - rates["nii_scen"][:4]).sum()) if rates is not None else 0.0  # lost NII
    loopholes = pd.DataFrame(
        [
            dict(assumption="Held-to-maturity losses never reach capital", reality="Sell any HTM bond and the whole book is reclassified: its full unrealised loss counts", cet1_pp=cpp(htm_full_loss * 1e9), liquidity_bn=0.0),
            dict(assumption="Credit losses equal the scenario's expected loss", reality="The 99th-percentile outcome of the same scenario", cet1_pp=cpp(tail_extra), liquidity_bn=0.0),
            dict(assumption="Our B-rated default probabilities are right", reality=f"In the synthetic default history, B-rated firms default {mult_b:.1f}x as often as modelled", cet1_pp=cpp(b_extra), liquidity_bn=0.0),
            dict(assumption="Treasuries hedge an equity sell-off", reality=f"Before 2021 yields fell {beta_pre:.1f}bp per 1% fall in stocks; since 2022 they rise about {-beta_post:.1f}bp", cet1_pp=cpp(ust_hedge_gap), liquidity_bn=0.0),
            dict(assumption="Deposit costs follow our static betas", reality="Betas rise as rates move through 3-4% and balances move to money funds (4 quarters of NII)", cet1_pp=cpp(dep_nii_gap * 1e9), liquidity_bn=0.0),
            dict(assumption="Uninsured deposits leave over a month at 25%", reality="2023-style digital run: 50% in 30 days", cet1_pp=0.0, liquidity_bn=-fast_out),
            dict(assumption="Margin we post is stable", reality="CCP initial margin doubles; one-notch downgrade triggers CSA collateral", cet1_pp=0.0, liquidity_bn=-(BANK["ccp_im_posted"] + BANK["downgrade_collateral"])),
            dict(assumption=f"Market and credit risk diversify ({assumed_div:.0f}%)", reality=f"Simulated jointly they diversify {joint_div:.0f}%, so combined economic capital is higher", cet1_pp=0.0, liquidity_bn=0.0),
        ]
    )
    # economic-capital effect: same standalone 99.9% capital, less diversification credit (acting late is not a loophole:
    # the scenario result already assumes no actions, so timing only changes what the actions are worth)
    div_extra_mm = (assumed_div - joint_div) / 100 * (joint["mkt_var"] + joint["cr_var"]) / 1e6
    loopholes["econ_capital_mm"] = 0.0
    loopholes.loc[loopholes.assumption.str.startswith("Market and credit"), "econ_capital_mm"] = div_extra_mm
    capital_loopholes = loopholes.cet1_pp.sum()
    say("\n[13c] LOOPHOLES: assumptions that fail in stress (CET1 points after tax; liquidity $bn)")
    say(loopholes.round(2).to_string(index=False))
    say(f"    Stock-bond slope (10y yield change per +1% Nasdaq return): {beta_pre:+.2f}bp in 2000-2020 vs {beta_post:+.2f}bp since 2022 (real data). Old relationship implies {ust_assumed:+.0f}bp for this scenario vs +{SCENARIO['shocks'][2]:.0f}bp.")
    say(f"    CET1 with all capital loopholes: {cap['ratio_1'] * 100 + capital_loopholes:.2f}% (target {BANK['cet1_target'] * 100:.0f}%); liquidity cover with the run, margin and downgrade outflows: {alm['coverage_post']:.2f}x -> {cov_fail:.2f}x")
    # ---- 13f. Residual risk: rerun the scenario with each hedge and action in place -----------
    say("\n[13f] RESIDUAL RISK: scenario loss before and after each mitigant ($mm, pre-tax; actions taken now)")
    # Loans: same draws, Software/Tech and Private Credit exposure cut by 30%
    lb_mit = lb.copy()
    cut = lb_mit["sector_name"].isin(foc)
    lb_mit.loc[cut, ["drawn", "undrawn"]] *= 0.70
    l_g2, _, sl_g2 = simulate_credit_losses(lb_mit, rng_at(cr_state_g), n_cr, "gauss")
    l_c2, _, sl_c2 = simulate_credit_losses(lb_mit, rng_at(cr_state_c), n_cr, "gauss", z_fixed=z_scn, ccf=BANK["stress_ccf"], ccf_default=0.95)
    idx_foc = [SECTORS.index(x) for x in foc]
    loan_before = float((sl_c.mean(0) - sl_g.mean(0))[idx_foc].sum()) / 1e6
    loan_after = float((sl_c2.mean(0) - sl_g2.mean(0))[idx_foc].sum()) / 1e6
    loan_tail = dict(q99_before=np.quantile(l_c, 0.99) / 1e6, q99_after=np.quantile(l_c2, 0.99) / 1e6, el_before=l_c.mean() / 1e6, el_after=l_c2.mean() / 1e6)
    # Equity and volatility book: full revaluation with tech cut 25% and 80% puts bought on half the notional
    eq_before = -(comps["Tech equity"] + comps["Broad equity"] + comps["Short index puts"]) / 1e6
    eq_after = -(0.75 * comps["Tech equity"] + comps["Broad equity"] + comps["Short index puts"] + (p80_end - p80_now)) / 1e6
    # AFS: full revaluation on the curve before and after the existing swap hedge
    afs_rate = rates["afs_rate_only"] * 1e3 if rates is not None else alm["afs_loss"] * 1e3
    afs_spread = (rates["afs_unhedged_loss"] - rates["afs_rate_only"]) * 1e3 if rates is not None else 0.0
    afs_hedge = rates["afs_hedge_gain"] * 1e3 if rates is not None else 0.0
    hedge_n = rates["hedge_N"] if rates is not None else 0.0
    rr = [
        ("AFS bonds: interest-rate risk", afs_rate, f"Pay-fixed swaps raised from 35% to 60% of DV01 (if done now)", afs_rate - afs_hedge * 0.60 / BANK["afs_hedged"], "Hedge covers 60% of the duration; swap-Treasury basis"),
        ("AFS bonds: credit-spread risk", afs_spread, "None (rate swaps do not hedge spreads)", afs_spread, "Spread widening on corporate bonds is unhedged"),
        ("Trading book: high-yield credit", -comps["HY credit"] / 1e6, "CDX HY protection", -(comps["HY credit"] + comps["CDX HY hedge"]) / 1e6, "Index hedge is smaller than the bonds and moves differently (basis)"),
        ("Helix default during the shock", hx_before, "Raise margin to 20%, zero threshold (if done now)", hx_after, "Exposure still builds over the 10-day close-out in a falling market"),
        ("Software/Tech and private-credit loans", loan_before, "Sell 30% of the loans (if done now)", loan_after, "70% of the book stays; in stress only half can be sold"),
        ("Equity and volatility (tech, index, sold puts)", eq_before, "Cut tech 25% and buy 80% puts (if done now)", eq_after, "Sold puts keep their gamma and vega; broad equity is unhedged"),
    ]
    residual_df = pd.DataFrame(rr, columns=["risk", "inherent_mm", "mitigant", "residual_mm", "driver"])
    residual_df["mitigation_mm"] = residual_df["inherent_mm"] - residual_df["residual_mm"]
    residual_df["remaining_pct"] = residual_df["residual_mm"] / residual_df["inherent_mm"] * 100
    say(residual_df[["risk", "inherent_mm", "residual_mm", "remaining_pct"]].round(1).to_string(index=False))
    say(f"    Total: {residual_df.inherent_mm.sum():,.0f}mm before, {residual_df.residual_mm.sum():,.0f}mm residual ({residual_df.residual_mm.sum() / residual_df.inherent_mm.sum():.0%} left)")
    say(f"    Helix rerun on the same 5,000 market paths: close-out exposure {hx_before / (1 - CP_R):,.0f} -> {hx_after / (1 - CP_R):,.0f}mm")
    say(f"    Loan book rerun on the same draws: scenario EL {loan_tail['el_before']:,.0f} -> {loan_tail['el_after']:,.0f}mm; 99th percentile {loan_tail['q99_before']:,.0f} -> {loan_tail['q99_after']:,.0f}mm")
    say(f"    Capital: actions close {acts_df.net_now_pp.sum():.2f} of the {-capital_loopholes:.2f} points opened by the loopholes; {-capital_loopholes - acts_df.net_now_pp.sum():.2f} points remain")
    # Model risk: how far key numbers move across reasonable modelling choices
    mr_1d = mr.set_index("method")["VaR99"] / 1e6
    mr_1d = mr_1d[[m for m in mr_1d.index if "10-day" not in m and "Stressed" not in m]]
    crx, pdb = cr.set_index("model"), pdbt.set_index("grade").loc["B"]
    mrisk = [
        ("1-day 99% VaR, trading book", f"${mr_1d.min():.0f}mm to ${mr_1d.max():.0f}mm across {len(mr_1d)} methods", mr_1d.max() / mr_1d.min()),
        ("1-in-1,000 loan-book loss", f"${crx.loc['Gaussian copula', 'VaR999']:,.0f}mm (Gaussian) vs ${crx.loc['t copula (nu=6)', 'VaR999']:,.0f}mm (t copula)", crx.loc["t copula (nu=6)", "VaR999"] / crx.loc["Gaussian copula", "VaR999"]),
        ("B-rated default rate", f"{pdb['model_PD'] * 100:.1f}% modelled vs {pdb['observed_DR'] * 100:.1f}% in the synthetic default history", pdb["observed_DR"] / pdb["model_PD"]),
        ("Market-credit diversification", f"{agg[0]['diversification_pct']:.0f}% assumed vs {joint['divers']:.0f}% estimated jointly", agg[0]["diversification_pct"] / joint["divers"]),
    ]
    if rates is not None:
        mrisk.insert(2, ("Scenario loss of economic value", f"${abs(rates['deve_static']) * 1e3:,.0f}mm (static deposits) vs ${abs(rates['deve']) * 1e3:,.0f}mm (behavioural)", rates["deve"] / rates["deve_static"]))
    model_risk_df = pd.DataFrame(mrisk, columns=["measure", "range", "high_to_low"])
    say("    Model risk (range across reasonable modelling choices):")
    say(model_risk_df.round(2).to_string(index=False))

    # ---- 13e. Nine-quarter capital path (scenario quarter, then the downturn and the rate path play out) ----
    cap_path = None
    if rates is not None:
        Qn = 9
        t_ = BANK["tax"]
        nii0 = float(rates["nii_base"][0])
        other0 = BANK["ppnr_q"] - nii0
        ead_all = lb["drawn"] + BANK["stress_ccf"] * lb["undrawn"]
        z2 = z_scn[lb["sector"].values] * BANK["year2_z_share"]
        el2 = float((ead_all * lb["lgd"] * (conditional_pd(lb["pd"].values, lb["rho"].values, z2) - lb["pd"].values)).sum()) / 1e9
        afs_l = RE.afs_path_loss(rates, SCENARIO["shocks"][3], Qn)
        afs_l[1] = alm["afs_loss"]
        rows_, cet1_a, cet1_b, rwa_ = [], cap["cet1_1"], cap["cet1_1"], cap["rwa_1"]
        cet1_c = cap["cet1_1"] + capital_loopholes / 100 * cap["rwa_1"]
        rows_.append(dict(q=1, nii=float(rates["nii_scen_static"][0]), other=other0 * (1 - BANK["fee_drop_path"][0]), credit=0.0, oci=-alm["afs_loss"], dist_a=0.0, dist_b=0.0, rwa=rwa_, cet1_a=cet1_a, cet1_b=cet1_b, cet1_c=cet1_c))
        for q in range(2, Qn + 1):
            nii_q = float(rates["nii_scen"][q - 1])
            oth = other0 * (1 - BANK["fee_drop_path"][q - 1])
            fund = alm["funding_cost_q"] * (1.0 if q == 2 else 0.5 if q == 3 else 0.0)
            cred = el2 / 4 if q <= 5 else 0.0
            oci = -(afs_l[q] - afs_l[q - 1]) * (1 - t_)
            inc = (nii_q + oth - fund - cred) * (1 - t_)
            div = BANK["dividend_q"]
            bb = BANK["planned_buyback_q"]
            rwa_ = rwa_ * (1 + BANK["rwa_growth_path"][q - 1])
            cet1_a += inc + oci - div - bb
            cet1_b += inc + oci - div - (0.0 if q <= 3 else bb)
            bb_c = bb if cet1_c / rwa_ >= BANK["cet1_target"] else 0.0  # buybacks only once back at target
            cet1_c += inc + oci - div - bb_c
            rows_.append(dict(q=q, nii=nii_q, other=oth - fund, credit=-cred, oci=oci, dist_a=-(div + bb), dist_b=-(div + (0.0 if q <= 3 else bb)), rwa=rwa_, cet1_a=cet1_a, cet1_b=cet1_b, cet1_c=cet1_c))
        cap_path = pd.DataFrame(rows_)
        cap_path["ratio_a"] = cap_path.cet1_a / cap_path.rwa * 100
        cap_path["ratio_b"] = cap_path.cet1_b / cap_path.rwa * 100
        cap_path["ratio_c"] = cap_path.cet1_c / cap_path.rwa * 100
        back = cap_path.loc[cap_path.ratio_c >= BANK["cet1_target"] * 100, "q"]
        q_back = int(back.iloc[0]) if len(back) else None
        say("\n[13e] NINE-QUARTER CAPITAL PATH ($bn; Q1 = the scenario quarter bridge; from Q2 behavioural deposits, year-two credit losses, AFS pull-to-par, dividends and buybacks)")
        say(cap_path.round(3).to_string(index=False))
        ja, jb = cap_path.ratio_a.idxmin(), cap_path.ratio_b.idxmin()
        say(f"    Year-two incremental credit loss {el2 * 1e3:,.0f}mm (sector factors at {BANK['year2_z_share']:.0%} of year one)")
        say(f"    Trough CET1: {cap_path.ratio_a[ja]:.2f}% in Q{int(cap_path.q[ja])} with planned buybacks; {cap_path.ratio_b[jb]:.2f}% in Q{int(cap_path.q[jb])} with buybacks paused in Q2-Q3; Q9 {cap_path.ratio_a.iloc[-1]:.2f}% / {cap_path.ratio_b.iloc[-1]:.2f}%")
        say(f"    With the capital loopholes in Q1 ({cap_path.ratio_c.iloc[0]:.2f}%), buybacks stop and CET1 is back at the {BANK['cet1_target'] * 100:.0f}% target in " + (f"Q{q_back}" if q_back else "more than nine quarters") + f"; Q9 {cap_path.ratio_c.iloc[-1]:.2f}%")

    if episodes is not None:
        say("\n[13d] HISTORICAL US EPISODES vs SCENARIO (real data)")
        say((episodes.drop(columns=["ig_bp", "hy_bp", "hy_peak_bp"]) if PUBLIC_OUTPUTS else episodes).round(1).to_string(index=False))

    # ---- 12. Reverse stress -----------------------------------------------------------
    target = 750e6
    Sig_q = np.cov(dX[N_CALM - 2000 : N_CALM][reg[N_CALM - 2000 : N_CALM] == 1].T) * N_STRESS
    x_rs, dist, k_star, d_lin = reverse_stress(book, Sig_q, target, N_STRESS)
    say(f"\n[12] REVERSE STRESS TEST: most-likely quarter scenario (stress-regime covariance) that loses {mm(target)} on the trading book")
    for f, u, v, s_ in zip(FACTORS, F_UNIT, x_rs, SCENARIO["shocks"]):
        a_ = f"{np.expm1(v) * 100:+.1f}%" if u == "log-ret" else f"{v:+.0f} {u}"
        b_ = f"{np.expm1(s_) * 100:+.1f}%" if u == "log-ret" else f"{s_:+.0f} {u}"
        say(f"    {f:<9} reverse: {a_:>12}   (designed scenario: {b_})")
    say(f"    Mahalanobis distance {dist:.2f} (linear approx {d_lin:.2f}); full-reval scaling k={k_star:.2f}; one-sided normal prob ~ {stats.norm.sf(dist):.2e}")

    # ---- Output -----------------------------------------------------------------------
    RESULTS.update({k_: v for k_, v in locals().items() if k_ not in ("figs",)})
    summary = dict(
        scenario=SCENARIO["name"],
        asof=ASOF_DATE,
        market_risk_mm=mr.set_index("method")[["VaR99", "ES97.5"]].div(1e6).round(2).to_dict(),
        trading_scenario_pnl_mm=round(trading_loss / 1e6, 1),
        cva_base_mm=round(cva_base / 1e6, 1),
        cva_stressed_mm=round(cva_str / 1e6, 1),
        loan_book=cr.set_index("model").round(1).to_dict(),
        integrated_total_mm=round(total / 1e6, 1),
        waterfall_mm={k_: round(v / 1e6, 1) for k_, v in items.items()},
        pd_backtest=dict(hosmer_lemeshow=hl, hl_p=hl_p, auroc=auc),
        sector_z=dict(zip(SECTORS, np.round(z_scn, 2))),
        sector_r2=dict(zip(SECTORS, np.round(scm["r2"], 2))),
        stressed_cds_bp=dict(zip(cp_df["counterparty"], cp_df["stressed_CDS_bp"].round(0))),
        joint_simulation={k_: round(v / 1e6, 1) if "var" in k_ or "es" in k_ else round(v, 3) for k_, v in joint.items()},
        bank=dict(
            cet1_ratio_pre=cap["ratio_0"],
            cet1_ratio_post=cap["ratio_1"],
            cet1_bridge_pp=cap["bridge"],
            headroom_bn=cap["headroom"],
            capacity_pre_tax_bn=cap["capacity_pre_tax"],
            afs_oci_bn=-alm["afs_loss"],
            htm_unreal_bn=-alm["htm_unreal"],
            dnii_q_bn=alm["dnii_q"],
            deve_bn=alm["deve"],
            liquidity_coverage_pre=alm["coverage_pre"],
            liquidity_coverage_post=alm["coverage_post"],
            survival_days=alm["survival_days"],
        ),
        rates=(None if rates is None else dict(asof=str(rates["asof"].date()), nss_rmse_bp=rates["nss_rmse_bp"], deve_bn=rates["deve"], deve_static_bn=rates["deve_static"], irrbb=rates["shocks"].to_dict(), nii_base_mm=list(rates["nii_base"] * 1e3), nii_scen_mm=list(rates["nii_scen"] * 1e3), pca_explained=list(rates["pca"]["explained"]), scenario_mahalanobis=rates["plaus"]["mahal"])),
        capital_path=(None if cap_path is None else cap_path.round(4).to_dict(orient="list")),
        runtime_s=round(time.time() - t0, 1),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    with PdfPages(OUT / "stress_report.pdf") as pdf:
        lines = "\n".join(_REPORT).split("\n")
        per = 80
        for i in range(0, len(lines), per):
            fig = plt.figure(figsize=(11, 8.5))
            fig.text(0.03, 0.97, "\n".join(lines[i : i + per]), family="monospace", fontsize=5.6, va="top")
            pdf.savefig(fig)
            plt.close(fig)
        for name, f in figs:
            f.savefig(OUT / f"{name}.png", bbox_inches="tight")
            pdf.savefig(f, bbox_inches="tight")
            plt.close(f)
    (OUT / "report.txt").write_text("\n".join(_REPORT))
    say(f"\nDone in {time.time() - t0:.1f}s. Outputs in ./{OUT}/")


if __name__ == "__main__":
    main()
