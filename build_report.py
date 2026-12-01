#!/usr/bin/env python3
"""
build_report.py
===============
Runs integrated_stress_model.py and typesets a sell-side-research-style PDF from its results:
cover with key points, a single indented text column, full-width two-panel exhibits with
source lines, and a disclosure appendix.

    python build_report.py            # full model run (~30 s) + PDF
    python build_report.py --fast     # quicker, fewer simulations

Output: stress_output/Integrated_Stress_Test_Report.pdf
The issuing firm, the institution and all counterparties are fictional; all data are synthetic.
"""

from __future__ import annotations
import re

import io
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from reportlab.lib import colors
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle

import integrated_stress_model as M
import rates_engine as M_RE

# ----------------------------------------------------------------------------------------------
# Identity (fictional)
# ----------------------------------------------------------------------------------------------
FIRM = "Atlas Meridian"
FIRM_SUB = "Risk Research"
SERIES = "Firmwide Risk Analyst"
REPORT_DATE = "1 December 2026"
STAMP = "1 December 2026 | 2:00PM EST"
TITLE = "Integrated Stress Test 2027: AI Unwind Meets the Bond Vigilantes"
OUT_PDF = M.OUT / "Integrated_Stress_Test_Report.pdf"

# palette: research-style navy / blues with muted green-red
NAVY, BLUE, LBLUE, PALE = "#1B2F5B", "#4F81BD", "#A7C1DD", "#DCE6F1"
GREEN, RED, AMBER, GREY, INK = "#5B9E5B", "#C0504D", "#D08C2E", "#7F7F7F", "#000000"

LIB = Path("/usr/share/fonts/truetype/liberation")
try:  # Liberation fonts for the PDF; charts fall back to matplotlib's default font if they are missing
    for name, file in (("Sans", "LiberationSans-Regular.ttf"), ("Sans-B", "LiberationSans-Bold.ttf"), ("Sans-I", "LiberationSans-Italic.ttf"), ("Sans-BI", "LiberationSans-BoldItalic.ttf"), ("Serif", "LiberationSerif-Regular.ttf"), ("Serif-B", "LiberationSerif-Bold.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(LIB / file)))
    addMapping("Sans", 0, 0, "Sans")
    addMapping("Sans", 1, 0, "Sans-B")
    addMapping("Sans", 0, 1, "Sans-I")
    addMapping("Sans", 1, 1, "Sans-BI")
    for f in LIB.glob("LiberationSans-*.ttf"):
        font_manager.fontManager.addfont(str(f))
except Exception:
    pass

plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 6.6,
        "axes.titlesize": 7,
        "axes.labelsize": 6.4,
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.5,
        "axes.grid": False,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "legend.fontsize": 5.9,
        "legend.frameon": False,
        "axes.unicode_minus": True,
    }
)

W, H = letter
LM = RM = 0.62 * inch
TM, BM = 0.9 * inch, 0.75 * inch
CW = W - LM - RM
INDENT = 2.05 * inch  # text column starts here (exhibits use the full width)

S = {
    "body": ParagraphStyle("body", fontName="Sans", fontSize=9.4, leading=13.2, leftIndent=INDENT, spaceAfter=7, allowWidows=0, allowOrphans=0),
    "h2": ParagraphStyle("h2", fontName="Sans-B", fontSize=9.6, leading=13, leftIndent=INDENT, spaceBefore=6, spaceAfter=3, keepWithNext=1),
    "ex": ParagraphStyle("ex", fontName="Sans-B", fontSize=8, leading=10, spaceBefore=4, spaceAfter=3),
    "note": ParagraphStyle("note", fontName="Sans", fontSize=6.6, leading=8.4, spaceBefore=1),
    "src": ParagraphStyle("src", fontName="Sans", fontSize=6.6, leading=8.4, spaceBefore=2, spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="Sans", fontSize=7.4, leading=9.2),
    "cellb": ParagraphStyle("cellb", fontName="Sans-B", fontSize=7.4, leading=9.2),
    "cellr": ParagraphStyle("cellr", fontName="Sans", fontSize=7.4, leading=9.2, alignment=2),
    "cellrb": ParagraphStyle("cellrb", fontName="Sans-B", fontSize=7.4, leading=9.2, alignment=2),
    "kicker": ParagraphStyle("kicker", fontName="Sans-B", fontSize=9.5, leading=12, spaceAfter=4, leftIndent=12),
    "title": ParagraphStyle("title", fontName="Serif", fontSize=19, leading=23, spaceAfter=0, leftIndent=12),
    "bullet": ParagraphStyle("bullet", fontName="Sans", fontSize=9.2, leading=12.8, leftIndent=12, bulletIndent=0, spaceAfter=7, bulletFontName="Sans", bulletFontSize=7),
    "side_n": ParagraphStyle("side_n", fontName="Sans-B", fontSize=7.6, leading=9.5),
    "side": ParagraphStyle("side", fontName="Sans", fontSize=6.6, leading=8.4, spaceAfter=6),
    "h2plain": ParagraphStyle("h2plain", fontName="Serif", fontSize=13, leading=16, spaceAfter=8, keepWithNext=1),
    "disc_h": ParagraphStyle("disc_h", fontName="Sans-B", fontSize=8, leading=10, spaceBefore=6, spaceAfter=2),
    "disc": ParagraphStyle("disc", fontName="Sans", fontSize=7, leading=9, spaceAfter=4),
    "box_h": ParagraphStyle("box_h", fontName="Sans-B", fontSize=8.4, leading=11, spaceAfter=3),
    "box": ParagraphStyle("box", fontName="Sans", fontSize=8.2, leading=11, spaceAfter=4),
}
SRC = "Source: Atlas Meridian Risk Research, integrated stress model (synthetic data)"


def sg(x):
    return "0.00" if abs(x) < 0.005 else f"{x:+.2f}"


def P(t, st="body"):
    return Paragraph(t, S[st])


def neg(x):
    return str(x).replace("-", "−")


# ----------------------------------------------------------------------------------------------
# Exhibits and tables
# ----------------------------------------------------------------------------------------------
_EX = [0]


def fig_image(fig, width=CW):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=230, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    iw, ih = ImageReader(buf).getSize()
    buf.seek(0)
    return Image(buf, width=width, height=width * ih / iw, hAlign="LEFT")


def exhibit(title, flowable, source=SRC, note=None, label=None):
    if label is None:
        _EX[0] += 1
        label = str(_EX[0])
    parts = [P(f"Exhibit {label}: {title}", "ex"), flowable]
    if note:
        parts.append(P(note, "note"))
    parts.append(P(source, "src"))
    return KeepTogether(parts)


def rtable(rows, widths, num_from=1, bold_last=False):
    """Research-style ruled table: bold header, thin rules, numbers right-aligned."""
    data = []
    for i, r in enumerate(rows):
        out = []
        for j, c in enumerate(r):
            last = bold_last and i == len(rows) - 1
            if i == 0:
                st = "cellb" if j < num_from else "cellrb"
            elif j >= num_from:
                st = "cellrb" if last else "cellr"
            else:
                st = "cellb" if last else "cell"
            c = re.sub(r"&(?!(amp|lt|gt|#\d+);)", "&amp;", str(c))
            out.append(Paragraph(neg(c) if (i and j >= num_from) else c, S[st]))
        data.append(out)
    t = Table(data, colWidths=widths, hAlign="LEFT")
    ts = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.HexColor(NAVY)),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(NAVY)),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, colors.HexColor("#BFBFBF")),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.HexColor(NAVY)),
    ]
    if bold_last:
        ts.append(("LINEABOVE", (0, -1), (-1, -1), 0.6, colors.HexColor(NAVY)))
    t.setStyle(TableStyle(ts))
    return t


# ----------------------------------------------------------------------------------------------
# Chart style
# ----------------------------------------------------------------------------------------------
def sty(ax, title, unit_l=None, unit_r=None, right_ticks=True):
    ax.set_title(title, fontsize=7, pad=12 if (unit_l or unit_r) else 5)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
    ax.tick_params(right=right_ticks, labelright=False)
    if unit_l:
        ax.text(0, 1.015, unit_l, transform=ax.transAxes, fontsize=6.2, va="bottom", ha="left")
    if unit_r:
        ax.text(1, 1.015, unit_r, transform=ax.transAxes, fontsize=6.2, va="bottom", ha="right")


def pair(fa, fb, h=2.38, ratio=(1, 1)):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, h), gridspec_kw={"width_ratios": ratio, "wspace": 0.42})
    fa(a)
    fb(b)
    return fig


SEC_SHORT = {"Software/Tech": "Software/Tech", "Private Credit/BDC": "Private credit", "Commercial RE": "Comm. real estate", "Consumer": "Consumer", "Energy": "Energy", "Financials": "Financials", "Industrials": "Industrials", "Utilities": "Utilities"}
FAC_SHORT = ["Tech eq.", "Broad eq.", "UST 10y", "IG OAS", "HY OAS", "USD", "WTI", "Eq. vol"]


def m2(x):
    return "0.00" if abs(x) < 0.005 else f"{x:+.2f}".replace("-", "−")


# ----------------------------------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------------------------------
SRC_MIX = "Source: FRED (Federal Reserve, Nasdaq, S&amp;P DJI), Cboe, US EIA; bank portfolio synthetic; Atlas Meridian Risk Research"
SRC_MKT = "Source: FRED (Federal Reserve, Nasdaq, S&amp;P DJI), Cboe, US EIA; Atlas Meridian Risk Research"
SRC_BANK = "Source: Atlas Meridian Risk Research, integrated stress model (bank portfolio synthetic, market data real)"
SEC_SHORT = {"Software/Tech": "Software/Tech", "Private Credit/BDC": "Private credit", "Commercial RE": "Comm. real estate", "Consumer": "Consumer", "Energy": "Energy", "Financials": "Financials", "Industrials": "Industrials", "Utilities": "Utilities"}


def m2(x):
    return "0.00" if abs(x) < 0.005 else f"{x:+.2f}".replace("-", "−")


def p_pass_fail(ax, cap, loopholes, target):
    names = {"Trading book (full reval)": "Trading\nbook", "CVA mark-to-market": "CVA", "Loan book incr. expected loss": "Loan\nbook", "Transaction costs (de-risk 50%, re-hedge)": "T-costs", "AFS securities (OCI)": "AFS\nbonds", "Stressed pre-provision earnings": "Earnings", "RWA inflation": "Higher\nRWA"}
    br = [(names.get(k, "Helix\ndefault" if k.startswith("JTD") else k), v) for k, v in cap["bridge"].items()]
    small = sum(v for _, v in br if abs(v) < 0.02)
    br = [b for b in br if abs(b[1]) >= 0.02]
    if abs(small) >= 0.005:
        br.append(("Other", small))
    lp_short = {"Held-to-maturity losses never reach capital": "HTM\nlosses", "Deposit costs follow our static betas": "Deposit\nbetas", "Credit losses equal the scenario's expected loss": "Tail credit\nloss", "Our B-rated default probabilities are right": "B-rated\nPDs", "Treasuries hedge an equity sell-off": "Treasury\nhedge"}
    lp = [(lp_short[r.assumption], r.cet1_pp) for r in loopholes.itertuples() if abs(r.cet1_pp) > 1e-6]
    start = cap["ratio_0"] * 100
    x, run = 0, start
    ax.bar(x, start, color=LBLUE, width=0.62, edgecolor=NAVY, lw=0.4)
    ax.text(x, start + 0.15, f"{start:.1f}", ha="center", fontsize=6.6, fontweight="bold")
    labels = ["Today"]
    for lab, v in br:
        x += 1
        ax.bar(x, abs(v), bottom=run + min(v, 0), color=RED if v < 0 else GREEN, width=0.62)
        ax.text(x, run + max(v, 0) + 0.12, m2(v), ha="center", fontsize=5.9)
        run += v
        labels.append(lab)
    x += 1
    ax.bar(x, run, color=NAVY, width=0.62)
    ax.text(x, run + 0.15, f"{run:.1f}", ha="center", fontsize=6.6, fontweight="bold")
    labels.append("Scenario\nresult")
    for lab, v in lp:
        x += 1
        ax.bar(x, abs(v), bottom=run + min(v, 0), color=AMBER, width=0.62)
        yl = run + 0.12
        if abs(yl - target * 100) < 0.3:  # keep the label clear of the target line
            yl = target * 100 + 0.22
        ax.text(x, yl, m2(v), ha="center", fontsize=5.9, bbox=dict(fc="white", ec="none", pad=0.3))
        run += v
        labels.append(lab)
    x += 1
    ax.bar(x, run, color=RED, width=0.62)
    ax.text(x, run + 0.15, f"{run:.1f}", ha="center", fontsize=6.6, fontweight="bold", color=RED)
    labels.append("If the\nassumptions\nfail")
    ax.axhline(target * 100, color="black", lw=0.8, ls="--")
    ax.text(x + 0.45, target * 100 + 0.15, f"{target * 100:.0f}%\ntarget", fontsize=6.0, va="bottom")
    ax.set_xticks(range(x + 1))
    ax.set_xticklabels(labels, fontsize=5.7)
    ax.set_xlim(-0.6, x + 1.2)
    ax.set_ylim(0, start + 1.4)
    ax.legend(handles=[Patch(color=RED, label="Scenario loss"), Patch(color=GREEN, label="Offset"), Patch(color=AMBER, label="Assumption that fails in stress")], loc="upper right", ncol=3)
    sty(ax, "CET1 Ratio: Scenario Result, Then the Assumptions That Fail", "Percent", "Percent")


def p_history(axes, levels, reg, asof):
    lv = levels.loc["2018-01-01":]
    rg = np.r_[reg, reg[-1]][-len(lv) :]
    for ax, col, ttl, u in zip(axes, ["TECH_EQ", "UST10Y", "WTI", "EQ_VOL"], ["Nasdaq Composite", "10-Year Treasury Yield", "WTI Oil", "VIX"], ["Index", "Percent", "$ per barrel", "Index"]):
        real, scen = lv.loc[:asof, col], lv.loc[asof:, col]
        lo, hi = lv[col].min(), lv[col].max()
        ax.fill_between(lv.index, lo, hi, where=rg == 1, color=RED, alpha=0.09, lw=0)
        ax.plot(real.index, real, color=NAVY, lw=0.7)
        ax.plot(scen.index, scen, color=RED, lw=1.0)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        sty(ax, ttl, u)


def p_rel(ax, rel, col, title):
    s = rel[col]
    ax.plot(s.index, s, color=NAVY, lw=0.8)
    ax.axhline(0, color="black", lw=0.5)
    if col in ("eq_vs_yield", "eq_vs_usd"):  # red: the hedge fails (yields or the dollar no longer cushion a sell-off)
        bad = s < 0 if col == "eq_vs_yield" else s > 0
        ax.fill_between(s.index, 0, s, where=bad, color=RED, alpha=0.25, lw=0)
        ax.fill_between(s.index, 0, s, where=~bad, color=BLUE, alpha=0.18, lw=0)
    ax.axvline(np.datetime64("2022-01-01"), color=GREY, lw=0.6, ls=":")
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(-1, 1)
    sty(ax, title, "Correlation", "Correlation")


def p_sector_loss(ax, sec_df):
    d = sec_df.sort_values("scenario_incr_loss_mm")
    focus = d["sector"].isin(["Software/Tech", "Private Credit/BDC"])
    ax.barh([SEC_SHORT[s] for s in d["sector"]], d["scenario_incr_loss_mm"], color=[NAVY if f else LBLUE for f in focus], height=0.62)
    for y, (v, m) in enumerate(zip(d["scenario_incr_loss_mm"], d["PD_multiple"])):
        ax.text(v + 2, y, f"{v:,.0f}  (PD ×{m:.1f})", va="center", fontsize=5.8)
    ax.set_xlim(0, d["scenario_incr_loss_mm"].max() * 1.6)
    sty(ax, "Incremental Credit Loss by Sector", "$mm", right_ticks=False)


def p_trading(ax, comps):
    d = sorted(comps.items(), key=lambda kv: kv[1])
    vals = np.array([v for _, v in d]) / 1e6
    ax.barh([k for k, _ in d], vals, color=[RED if v < 0 else GREEN for v in vals], height=0.62)
    for y, v in enumerate(vals):
        ax.text(v + (3 if v >= 0 else -3), y, neg(f"{v:,.0f}"), va="center", ha="left" if v >= 0 else "right", fontsize=5.9)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlim(vals.min() * 1.32, max(vals.max(), 0) + 45)
    sty(ax, "Trading Book P&L by Position", "$mm", right_ticks=False)


def p_tcost(ax, tc):
    d = tc.copy()
    d["calm_bp"] = d["calm_mm"] / d["size_mm"] * 1e4
    d["stress_bp"] = d["stress_mm"] / d["size_mm"] * 1e4
    d = d.sort_values("stress_bp")
    y = np.arange(len(d))
    ax.barh(y - 0.2, d["calm_bp"], height=0.38, color=LBLUE, label="Normal markets")
    ax.barh(y + 0.2, d["stress_bp"], height=0.38, color=RED, label="Stress")
    for yy, v, dd in zip(y, d["stress_bp"], d["stress_days"]):
        ax.text(v + 3, yy + 0.2, f"{v:.0f}bp" + (f", {dd:.0f} days" if dd > 1.5 else ""), va="center", fontsize=5.6)
    ax.set_yticks(y)
    ax.set_yticklabels(d["position"].str.replace(" (buy back)", " (vs notional)"), fontsize=5.9)
    ax.set_xlim(0, d["stress_bp"].max() * 1.45)
    ax.legend(loc="lower right")
    sty(ax, "Cost to Exit Each Position", "bp of position size", right_ticks=False)


def p_actions(ax, acts):
    d = acts.copy()
    short = {"Raise AFS rate hedge 35% -> 60%": "AFS rate hedge", "Cut Software/Tech and Private Credit loans 30%": "Cut Software/PC loans", "Helix and similar: 20% margin, zero threshold": "Helix margin terms", "Cut tech inventory 25%; buy 80% puts on half the notional": "Tech and put hedges", "Pause share buybacks for two quarters": "Pause buybacks"}
    y = np.arange(len(d))
    ax.barh(y - 0.2, d["net_now_pp"], height=0.38, color=GREEN, label="Act now")
    ax.barh(y + 0.2, d["net_stress_pp"], height=0.38, color=AMBER, label="Act after the shock")
    for yy, a, b in zip(y, d["net_now_pp"], d["net_stress_pp"]):
        ax.text(max(a, 0) + 0.01, yy - 0.2, m2(a), va="center", fontsize=5.6)
        ax.text(max(b, 0) + 0.01, yy + 0.2, m2(b), va="center", fontsize=5.6)
    ax.set_yticks(y)
    ax.set_yticklabels([short.get(a, a) for a in d["action"]], fontsize=5.9)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlim(min(0, d["net_stress_pp"].min()) - 0.05, d["net_now_pp"].max() * 1.3)
    ax.legend(loc="lower right")
    sty(ax, "Net CET1 Gain After Transaction Costs", "CET1 points, after tax", right_ticks=False)


def p_backtest(ax, dates, pnl, res, asof):
    d, p = np.array(dates), pnl / 1e6
    ax.bar(d, p, color=np.where(p < 0, "#A6A6A6", "#D9D9D9"), width=1.5)
    for m, c in (("HS-500", AMBER), ("FHS-GARCH", NAVY)):
        v = -res[m]["VaR99"] / 1e6
        ax.plot(d, v, color=c, lw=0.7, label=f"−VaR, {m}")
        e = p < v
        ax.scatter(d[e], p[e], color=c, s=4, zorder=5)
    ax.axvline(np.datetime64(asof), color=RED, lw=0.7, ls="--")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower left")
    sty(ax, "Daily P&L on Real US History vs 1-Day VaR 99%", "$mm", "$mm")


FACTOR_LABELS = {"TECH_EQ": "Tech equities", "BROAD_EQ": "Broad equities", "UST10Y": "10-year Treasury", "IG_OAS": "IG spread", "HY_OAS": "HY spread", "USD": "US dollar", "WTI": "WTI oil", "EQ_VOL": "Equity volatility"}


def tidy_model_fig(fig, titles=None, ylabel=None):
    """Bring a chart from integrated_stress_model.py into the report style: no duplicate titles, no minor ticks,
    readable factor names. titles: None removes axis titles, "keep" keeps them, a list replaces them."""
    if fig._suptitle is not None:
        fig._suptitle.set_visible(False)
    fig.canvas.draw()
    for i, ax in enumerate(fig.axes):
        ax.minorticks_off()
        ax.tick_params(labelsize=6.0, direction="in")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if titles is None or isinstance(titles, list):
            for loc in ("left", "center", "right"):
                ax.set_title("", loc=loc)
        if isinstance(titles, list):
            ax.set_title(titles[i], fontsize=7.2, fontweight="bold", loc="left")
        else:
            ax.title.set_fontsize(7.2)
        labels = [t.get_text() for t in ax.get_yticklabels()]
        if any(l in FACTOR_LABELS for l in labels):
            ax.set_yticks(ax.get_yticks())
            ax.set_yticklabels([FACTOR_LABELS.get(l, l) for l in labels])
        ax.xaxis.label.set_fontsize(6.2)
        ax.yaxis.label.set_fontsize(6.2)
        leg = ax.get_legend()
        if leg is not None:
            leg.set_frame_on(False)
            for t in leg.get_texts():
                t.set_fontsize(5.6)
    if ylabel is not None:
        fig.axes[0].set_ylabel(ylabel)
    return fig


def model_fig(make, w=7.4, h=3.0, titles=None, ylabel=None):
    """Draw one of integrated_stress_model.py's own charts in the report palette, size and style."""
    M.C_BLUE, M.C_RED, M.C_PURPLE, M.C_GREY, M.C_GREEN, M.C_ORANGE = NAVY, RED, AMBER, GREY, GREEN, AMBER
    fig = tidy_model_fig(make(), titles, ylabel)
    fig.set_size_inches(w, h)
    fig.tight_layout()
    return fig_image(fig, width=min(w * inch, CW))


def residual_table(R):
    """Residual risk as calculated by the model (section 13f)."""
    return R["residual_df"]


def model_risk_table(R):
    """Model-risk ranges as calculated by the model (section 13f)."""
    return R["model_risk_df"]


def p_residual(ax, df):
    d = df.iloc[::-1]
    y = np.arange(len(d))
    ax.barh(y + 0.2, d["inherent_mm"], height=0.38, color=LBLUE, label="Before mitigation")
    ax.barh(y - 0.2, d["residual_mm"], height=0.38, color=RED, label="Residual")
    for yy, (inh, res, pct) in zip(y, d[["inherent_mm", "residual_mm", "remaining_pct"]].values):
        ax.text(res + 4, yy - 0.2, f"{res:,.0f} ({pct:.0f}% left)", va="center", fontsize=5.6)
        ax.text(inh + 4, yy + 0.2, f"{inh:,.0f}", va="center", fontsize=5.6, color=GREY)
    ax.set_yticks(y)
    ax.set_yticklabels(d["risk"], fontsize=5.9)
    ax.set_xlim(0, d["inherent_mm"].max() * 1.3)
    ax.legend(loc="lower right")
    sty(ax, "Scenario Loss Before and After Hedges and Actions", "$mm, pre-tax", "$mm")


def kupiec_band(T, p=0.01, crit=3.841):
    xs = [x for x in range(0, int(T * p * 4) + 10) if M.kupiec_pof(x, T, p)[0] < crit]
    return min(xs), max(xs)


def p_breaches(ax, bt):
    """Exceptions vs the Kupiec 95% non-rejection band; colour by both tests (count and clustering)."""
    full = bt[bt.window == "full OOS"].set_index("model")
    T = int(full["days"].iloc[0])
    lo, hi = kupiec_band(T)
    x = np.arange(len(M.MODELS))
    ax.axhspan(lo, hi, color=PALE, zorder=0)
    ax.axhline(full["expected"].iloc[0], color="black", lw=0.6, ls="--", zorder=1)
    cols = []
    for m in M.MODELS:
        uc, ind = full.loc[m, "kupiec_p"] >= 0.05, full.loc[m, "christoffersen_p"] >= 0.05
        cols.append(NAVY if (uc and ind) else (AMBER if (uc or ind) else RED))
    ax.bar(x, full.loc[M.MODELS, "exceptions"], width=0.55, color=cols, zorder=2)
    for i, m in enumerate(M.MODELS):
        e = full.loc[m, "exceptions"]
        ax.text(i, e + 1.2, f"{int(e)}", ha="center", fontsize=6.2, fontweight="bold")
        ax.text(i, e + 5.0, f"count p={full.loc[m, 'kupiec_p']:.2f}\ncluster p={full.loc[m, 'christoffersen_p']:.2f}", ha="center", fontsize=4.9, linespacing=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(["Historical\n(500d)", "Age-\nweighted", "EWMA", "GARCH-\nfiltered"], fontsize=5.9)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, full["exceptions"].max() * 1.35)
    ax.legend(handles=[Patch(color=RED, label="Fails both tests"), Patch(color=AMBER, label="Fails one test"), Patch(color=NAVY, label="Passes both"), Patch(color=PALE, label=f"Count not rejected ({lo}–{hi})")], loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=5.2)
    sty(ax, f"VaR 99% Breaches, {T:,} Days (Expected {full['expected'].iloc[0]:.0f})", "Breaches", "Breaches")


def p_curve(ax, rt, curve_df):
    t = np.linspace(1 / 12, 30, 300)
    par = lambda c: np.array([c.par(x) for x in t]) * 100
    ya = curve_df.dropna().loc[: rt["asof"] - pd.Timedelta(days=365)].iloc[-1]
    T = [M_RE.TENOR_COLS[c] for c in ya.index]
    ax.plot(T, ya.values * 100, color=GREY, lw=0.8, ls="--", marker="o", ms=1.6, label=f"{ya.name:%b %Y} (actual)")
    ax.plot(t, par(rt["base"]), color=NAVY, lw=1.1, label=f"{pd.Timestamp(rt['asof']):%d %b %Y} (NSS fit)")
    ax.scatter([M_RE.TENOR_COLS[c] for c in rt["par0"].index], rt["par0"].values * 100, color=NAVY, s=7, zorder=5, label="Actual CMT yields")
    ax.plot(t, par(rt["scen"]), color=RED, lw=1.1, label="Scenario, end of quarter")
    ax.set_xlabel("Maturity (years)", fontsize=6.2)
    ax.legend(loc="lower right", fontsize=5.4)
    sty(ax, "US Treasury Par Curve: Actual, Fitted and Scenario", "Percent", "Percent")


def p_pca(ax, rt):
    pc = rt["pca"]
    names = ["Level", "Slope", "Curvature"]
    for k, (c, ls) in enumerate([(NAVY, "-"), (BLUE, "--"), (AMBER, ":")]):
        ax.plot(pc["tenors"], pc["loadings"][:, k], color=c, lw=1.1, ls=ls, marker="o", ms=1.8, label=f"{names[k]} ({pc['explained'][k]:.0%} of variance)")
    ax.axhline(0, color="black", lw=0.4)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 1, 2, 5, 10, 30])
    ax.set_xticklabels(["3m", "1y", "2y", "5y", "10y", "30y"])
    ax.legend(loc="lower right", fontsize=5.4)
    sty(ax, f"Principal Components of Daily Curve Moves, {pc['n_days']:,} Days", "Loading", "Loading")


KRD_GROUPS = [("AFS", BLUE), ("HTM", NAVY), ("Loans", AMBER), ("Deposits", GREEN), ("Debt", LBLUE), ("Other", GREY)]


def p_krd(ax, rt):
    k = rt["krd"].copy()
    other = k.drop(index=[g for g, _ in KRD_GROUPS if g != "Other" and g in k.index]).sum()
    k = k.reindex([g for g, _ in KRD_GROUPS[:-1]])
    k.loc["Other"] = other
    x = np.arange(k.shape[1])
    pos, negb = np.zeros(len(x)), np.zeros(len(x))
    for g, c in KRD_GROUPS:
        v = k.loc[g].values
        ax.bar(x, np.where(v > 0, v, 0), bottom=pos, color=c, width=0.65, label=g)
        ax.bar(x, np.where(v < 0, v, 0), bottom=negb, color=c, width=0.65)
        pos += np.where(v > 0, v, 0)
        negb += np.where(v < 0, v, 0)
    net = k.sum().values
    ax.set_ylim(min(negb.min(), net.min()) * 1.12, max(pos.max(), net.max()) * 1.25)
    ax.plot(x, net, color="black", marker="D", ms=2.6, lw=0.8, label="Net")
    ax.axhline(0, color="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:g}y" if t >= 1 else "3m" for t in rt["krd"].columns])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=7, fontsize=5.2, handlelength=1.2, columnspacing=0.8)
    sty(ax, f"Key-Rate Sensitivity of Economic Value (Net {net.sum():+.1f}mm per bp)", "$mm per +1bp", "$mm")


def p_irrbb(ax, rt, cet1):
    sh = rt["shocks"]
    labels = list(sh.index) + ["This scenario", "Scenario, static deposits"]
    vals = list(sh["deve"] / cet1 * 100) + [rt["deve"] / cet1 * 100, rt["deve_static"] / cet1 * 100]
    y = np.arange(len(labels))[::-1]
    cols = [RED if v < -15 else (AMBER if v < 0 else GREEN) for v in vals]
    cols[-2], cols[-1] = NAVY, LBLUE
    ax.barh(y, vals, color=cols, height=0.62)
    for yy, v in zip(y, vals):
        ax.text(v + (1.2 if v >= 0 else -1.2), yy, f"{v:+.0f}%", va="center", ha="left" if v >= 0 else "right", fontsize=5.7)
    ax.axvline(-15, color=RED, lw=0.7, ls="--")
    ax.text(-15.5, y[-1] - 0.45, "15% outlier line", fontsize=5.0, ha="right", va="center", color=RED)
    ax.axvline(0, color="black", lw=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.9)
    ax.set_ylim(y[-1] - 0.9, y[0] + 0.6)
    ax.set_xlim(min(vals) * 1.35, max(vals) * 1.45 + 2)
    sty(ax, "Change in Economic Value, % of CET1", "Percent of CET1", "Percent")


def p_nii(ax, rt):
    q = np.arange(1, 10)
    ax.plot(q, rt["nii_base"] * 1e3, color=GREY, lw=1.0, ls="--", marker="o", ms=2, label="Curve unchanged")
    ax.plot(q, rt["nii_scen_static"] * 1e3, color=BLUE, lw=1.0, marker="o", ms=2, label="Scenario, static deposit betas")
    ax.plot(q, rt["nii_scen"] * 1e3, color=RED, lw=1.2, marker="o", ms=2, label="Scenario, behavioural deposits")
    ax2 = ax.twinx()
    ax2.step(np.arange(0, 10), rt["idx_scen"] * 100, where="post", color=AMBER, lw=0.7, alpha=0.8)
    ax2.set_ylim(2.0, 6.0)
    ax2.tick_params(labelsize=5.8, direction="in")
    ax2.text(9.0, rt["idx_scen"][-1] * 100 + 0.12, "Fed funds\n(rhs, %)", fontsize=5.0, color=AMBER, ha="right")
    ax.set_xticks(q)
    ax.set_xticklabels([f"Q{i}" for i in q])
    ax.set_xlim(0.5, 9.5)
    ax.legend(loc="upper left", fontsize=5.3)
    sty(ax, "Net Interest Income by Quarter", "$mm", "Percent")


def p_ear(ax, rt):
    e = rt["dnii_mc"] * 1e3
    sc = (rt["nii_scen"][:4] - rt["nii_base"][:4]).sum() * 1e3
    ax.hist(e, bins=60, color=LBLUE, edgecolor="white", lw=0.2)
    for pctl, ls, nm in [(5, "--", "5th"), (1, ":", "1st")]:
        v = np.percentile(e, pctl)
        ax.axvline(v, color=NAVY, lw=0.9, ls=ls, label=f"{nm} percentile ({v:+.0f})")
    ax.axvline(sc, color=RED, lw=1.1, label=f"Scenario ({sc:+.0f})")
    ax.legend(loc="upper left", fontsize=5.3)
    sty(ax, f"12-Month NII Change, {len(e):,} Simulated Curves", "Paths", "$mm")
    ax.set_xlabel("$mm vs unchanged curve", fontsize=6.0)


def p_cap_path(ax, cp, target):
    q = cp["q"].values
    ax.plot(q, cp["ratio_a"], color=NAVY, lw=1.2, marker="o", ms=2.2, label="Scenario, distributions as planned")
    ax.plot(q, cp["ratio_b"], color=GREEN, lw=1.0, marker="o", ms=2.0, label="Scenario, buybacks paused Q2–Q3")
    ax.plot(q, cp["ratio_c"], color=RED, lw=1.2, marker="o", ms=2.2, label="With all loopholes, buybacks stop")
    ax.axhline(target * 100, color="black", lw=0.7, ls="--")
    ax.text(1.0, target * 100 - 0.45, f"{target * 100:.0f}% target", fontsize=5.4, ha="left")
    start = (M.BANK["total_equity"] - M.BANK["cet1_deductions"]) / M.BANK["rwa"] * 100
    ax.axhline(start, color=GREY, lw=0.6, ls=":")
    ax.text(1.0, start + 0.15, f"Today {start:.1f}%", fontsize=5.4, color=GREY)
    ax.set_xticks(q)
    ax.set_xticklabels([f"Q{int(i)}" for i in q])
    ax.set_ylim(min(cp["ratio_c"].min(), 6) - 0.8, max(cp["ratio_b"].max(), 14) + 0.8)
    ax.legend(loc="lower right", fontsize=5.3)
    sty(ax, "CET1 Ratio Over Nine Quarters", "Percent", "Percent")


def p_cap_sources(ax, cp, tax):
    """Sources of the CET1 change from Q1 to Q9 on the planned-distributions path, in points of Q9 RWA."""
    s = cp.iloc[1:]
    rwa9 = cp["rwa"].iloc[-1]
    items_ = [("Net interest income", (s["nii"] * (1 - tax)).sum()), ("Other revenue less costs", (s["other"] * (1 - tax)).sum()), ("Year-two credit losses", (s["credit"] * (1 - tax)).sum()), ("AFS pull to par", s["oci"].sum()), ("Dividends", -M.BANK["dividend_q"] * len(s)), ("Buybacks", -M.BANK["planned_buyback_q"] * len(s))]
    start = cp["ratio_a"].iloc[0]
    rwa_eff = cp["cet1_a"].iloc[0] / rwa9 * 100 - start
    items_.append(("Higher RWA", rwa_eff / 100 * rwa9))
    labels = [k for k, _ in items_]
    vals = [v / rwa9 * 100 for _, v in items_]
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=[GREEN if v > 0 else RED for v in vals], height=0.6)
    for yy, v in zip(y, vals):
        ax.text(v + (0.05 if v >= 0 else -0.05), yy, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=5.7)
    ax.axvline(0, color="black", lw=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.9)
    ax.set_xlim(min(vals) - 1.0, max(vals) + 1.3)
    sty(ax, f"Sources of the Change, Q1 to Q9 ({start:.1f}% to {cp['ratio_a'].iloc[-1]:.1f}%)", "CET1 points", "Points")


def _single(fn, h=2.6, w=7.4):
    fig, ax = plt.subplots(figsize=(w, h))
    fn(ax)
    return fig


def _four(fn):
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 1.85), gridspec_kw={"wspace": 0.45})
    fn(axes)
    return fig


# ----------------------------------------------------------------------------------------------
# Page furniture
# ----------------------------------------------------------------------------------------------
def on_cover(c, doc):
    c.saveState()
    c.setFont("Serif-B", 17)
    c.drawString(LM, H - 0.62 * inch, FIRM)
    c.setFont("Serif", 12.5)
    c.drawString(LM + pdfmetrics.stringWidth(FIRM, "Serif-B", 17) + 6, H - 0.62 * inch, FIRM_SUB)
    c.setFont("Sans-B", 8.6)
    c.drawRightString(W - RM, H - 0.5 * inch, "Firmwide Risk")
    c.drawRightString(W - RM, H - 0.66 * inch, STAMP)
    c.setFillColor(colors.HexColor(NAVY))
    c.rect(LM, H - 2.3 * inch, 3.2, 0.82 * inch, stroke=0, fill=1)
    c.setFillColor(colors.black)
    c.setLineWidth(0.4)
    c.line(LM, 1.05 * inch, LM + 4.6 * inch, 1.05 * inch)
    c.setFont("Sans", 7.6)
    c.drawString(LM, 0.88 * inch, "Market data are real US data to 27 November 2026. The institution and its portfolios are synthetic.")
    c.drawString(LM, 0.75 * inch, "Not a forecast or investment advice. See the Disclosure Appendix at the end of this report.")
    c.restoreState()


def on_page(c, doc):
    c.saveState()
    c.setFont("Sans", 7.6)
    c.drawString(LM, H - 0.5 * inch, f"{FIRM} {FIRM_SUB}")
    c.drawRightString(W - RM, H - 0.5 * inch, SERIES)
    c.setLineWidth(0.5)
    c.line(LM, H - 0.56 * inch, W - RM, H - 0.56 * inch)
    c.drawString(LM, 0.5 * inch, REPORT_DATE)
    c.drawRightString(W - RM, 0.5 * inch, str(c.getPageNumber()))
    c.restoreState()


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def main():
    M.main()
    R = M.RESULTS
    cap, alm, items, joint, agg = R["cap"], R["alm"], R["items"], R["joint"], R["agg"]
    acts, lp, ep, rel = R["acts_df"], R["loopholes"], R["episodes"], R["rel"]
    tc, hedge_tc, comps, sec_df = R["tc_full"], R["hedge_tc"], R["comps"], R["sec_df"]
    bt, pdbt, cp_df, cr = R["bt"], R["pdbt"], R["cp_df"], R["cr"].set_index("model")
    B, tax, rwa1 = M.BANK, M.BANK["tax"], cap["rwa_1"]
    asof = M.ASOF_DATE
    lev_now = dict(zip(M.FACTORS, M.ASOF_LEVEL))
    jtd_key = [k for k in items if k.startswith("JTD")][0]
    sw = sec_df.set_index("sector")
    fs = bt[bt.window == "full OOS"].set_index("model")
    nice = {"HS-500": "500-day historical simulation", "BRW-0.995": "age-weighted historical simulation", "EWMA-0.94": "EWMA", "FHS-GARCH": "GARCH-filtered historical simulation"}
    fails = [m for m in M.MODELS if fs.loc[m, "kupiec_p"] < 0.05]
    passes = [m for m in M.MODELS if m not in fails]
    words = {1: "One", 2: "Two", 3: "Three", 4: "Four", 0: "None"}
    b_row = pdbt.set_index("grade").loc["B"]
    helix = cp_df.set_index("counterparty").loc["Helix Macro Fund"]
    hcp = M.COUNTERPARTIES["Helix Macro Fund"]
    r0, r1, tgt = cap["ratio_0"] * 100, cap["ratio_1"] * 100, B["cet1_target"] * 100
    r_fail = r1 + lp["cet1_pp"].sum()
    headroom = cap["headroom"] * 1e3
    loan_loss = -items["Loan book incr. expected loss"] / 1e6
    trade_loss = -items["Trading book (full reval)"] / 1e6
    jtd_loss = -items[jtd_key] / 1e6
    afs_loss = alm["afs_loss"] * 1e3
    now_total, late_total = acts["net_now_pp"].sum(), acts["net_stress_pp"].sum()
    covid = ep.set_index("episode").loc["COVID crash"]
    gfc = ep.set_index("episode").loc["Global financial crisis"]
    y22 = ep.set_index("episode").loc["2022 inflation and rates shock"]
    nov = ep.set_index("episode").loc["Nov 2026 AI wobble (28 Oct-20 Nov)"]
    eqy = rel["eq_vs_yield"]
    tc_s, tc_c = tc["stress_mm"].sum(), tc["calm_mm"].sum()
    hy_tc = tc.set_index("position").loc["HY corporate bonds"]
    lpi = lp.set_index("assumption")

    rt, cp = R["rates"], R["cap_path"]
    sd = lambda v: f"{'+' if v >= 0 else '−'}${abs(v):,.0f}mm"
    cet1_0 = cap["cet1_0"]
    q_back = R["q_back"]
    curve_df = M_RE.load_curve(M.CURVE_FILE)
    htm_today = (rt["htm_book"] - rt["htm_pv0"]) * 1e3
    htm_scen = (rt["htm_book"] - rt["htm_pvs"]) * 1e3
    pu = rt["shocks"].loc["Parallel up", "deve"] / cet1_0 * 100
    worst_shock = rt["shocks"]["deve"].idxmin()
    nii12 = lambda v: (v[:4] - rt["nii_base"][:4]).sum() * 1e3
    nii_dyn, nii_sta = nii12(rt["nii_scen"]), nii12(rt["nii_scen_static"])
    ear = rt["dnii_mc"] * 1e3
    evar = rt["deve_mc"] * 1e3
    pl, pc = rt["plaus"], rt["pca"]
    mb = rt["mbs"].set_index("name")
    lvl_freq = float((rt["pca"]["q_scores"][:, 0] >= rt["plaus"]["scores"][0]).mean())
    lr_level = float(np.linalg.solve(np.eye(3) - rt["dl"]["Phi"], rt["dl"]["c"])[0] * 100)
    spread_mm = (rt["afs_unhedged_loss"] - rt["afs_rate_only"]) * 1e3
    leg, new = mb.loc["AFS agency MBS (2020-21)"], mb.loc["AFS agency MBS (2024-26)"]
    ff_mid = M.CP_BASE_STATE["r"] * 100
    cap_lp = lp[lp.cet1_pp.abs() > 1e-9]
    n_cap = len(cap_lp)
    words_l = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
    short = {
        "Held-to-maturity losses never reach capital": "that held-to-maturity losses stay out of capital",
        "Credit losses equal the scenario's expected loss": "that credit losses stay at the scenario average",
        "Our B-rated default probabilities are right": "that our B-rated default probabilities are right",
        "Treasuries hedge an equity sell-off": "that Treasuries still hedge equities",
        "Deposit costs follow our static betas": "that deposit costs follow static betas",
    }
    lp_list = [short.get(a, a) for a in cap_lp["assumption"]]
    lp_text = ", ".join(lp_list[:-1]) + " and " + lp_list[-1]
    kr = rt["krd"]
    dep_krd_3m = float(kr.loc["Deposits", 0.25])
    dep_krd_long = float(kr.loc["Deposits"].drop(0.25).sum())
    sec_krd = float(kr.loc[["AFS", "HTM"]].sum().sum() + rt["krd"].loc["Loans"].sum())
    full_bt = bt[bt.window == "full OOS"].set_index("model")
    T_bt = int(full_bt["days"].iloc[0])
    band_lo, band_hi = kupiec_band(T_bt)
    exp_bt = full_bt["expected"].iloc[0]
    sd_bt = np.sqrt(T_bt * 0.01 * 0.99)
    both = [m for m in M.MODELS if full_bt.loc[m, "kupiec_p"] >= 0.05 and full_bt.loc[m, "christoffersen_p"] >= 0.05]
    brw, fhs = full_bt.loc["BRW-0.995"], full_bt.loc["FHS-GARCH"]
    story = []
    # ================================================================== COVER
    story += [Spacer(1, 0.62 * inch), P("FIRMWIDE RISK ANALYST", "kicker"), P("Integrated Stress Test 2027: We Pass the Scenario, but Only on Assumptions That Fail in Stress", "title"), Spacer(1, 0.32 * inch)]
    bul = [
        f"<b>We pass, narrowly:</b> A one-quarter scenario combining an AI-capex unwind with a bond-market sell-off takes CET1 from {r0:.1f}% to {r1:.1f}%, ${headroom:,.0f}mm above our {tgt:.0f}% target. Every market input, including the full Treasury curve, is real US data to {pd.Timestamp(asof):%d %B %Y}.",
        f"<b>The pass rests on {words_l.get(n_cap, n_cap)} assumptions that fail in stress:</b> Corrected, they take CET1 to {r_fail:.1f}%, {tgt - r_fail:.1f} points below target. The largest is the held-to-maturity book: it already carries a ${htm_today / 1e3:.1f}bn unrealised loss (${htm_scen / 1e3:.1f}bn after the scenario), and it reaches capital the moment we sell a single bond from it.",
        f"<b>We carry more rate risk than our models show:</b> A standard +200bp parallel shock cuts economic value by {abs(pu):.0f}% of CET1, against a 15% supervisory outlier line. Once deposits behave as they did in 2022–23, the scenario's economic-value loss doubles and a small gain in net interest income becomes a loss.",
        f"<b>The stock-bond hedge has broken:</b> From 2000 to 2020 yields fell {R['beta_pre']:.1f}bp for every 1% fall in equities; since 2022 they have risen about {-R['beta_post']:.1f}bp. The old relationship implies {R['ust_assumed']:+.0f}bp on the 10-year here; we model +110bp.",
        f"<b>Timing decides the outcome:</b> Five actions add {now_total:.2f} points of CET1 if taken now but only {late_total:.2f} after the shock, and stressed exit costs run {tc_s / tc_c:.1f}x normal. If the loopholes hit, CET1 is not back at target until " + (f"Q{q_back}" if q_back else "after Q9") + " even with buybacks stopped.",
        f"<b>Liquidity holds, but the cushion halves:</b> {alm['coverage_post']:.1f}x to {R['cov_fail']:.1f}x of 30-day outflows under a 2023-style run, doubled clearing margin and a one-notch downgrade.",
    ]
    left = [Paragraph(t, S["bullet"], bulletText="■") for t in bul]
    side = [
        P("Enterprise Stress Testing", "side_n"),
        P("Firmwide Risk<br/>Atlas Meridian (fictional)", "side"),
        P("Prepared for", "side_n"),
        P("Board Risk Committee<br/>Chief Risk Officer", "side"),
        P("Data", "side_n"),
        P("Markets: real US data (FRED, Federal Reserve, Cboe, EIA) to 27 Nov 2026<br/>Institution: synthetic", "side"),
        P("Horizon", "side_n"),
        P("Shock quarter from 27 November 2026; capital projected over nine quarters", "side"),
    ]
    cover = Table([[left, side]], colWidths=[CW - 1.95 * inch, 1.95 * inch], hAlign="LEFT")
    cover.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (0, 0), 0), ("RIGHTPADDING", (0, 0), (0, 0), 18), ("LEFTPADDING", (1, 0), (1, 0), 6)]))
    story += [cover, NextPageTemplate("body"), PageBreak()]

    # ================================================================== 1. BOTTOM LINE
    story += [
        P("We Pass the Scenario, but Not Its Hidden Assumptions", "h2plain"),
        P(
            f"The scenario costs {round(r0, 1) - round(r1, 1):.1f} points of CET1, leaving us at {r1:.1f}%. On its own terms that is a pass. "
            "But every stress test rests on assumptions about what we can do and how markets and depositors behave, and "
            f"{words_l.get(n_cap, n_cap)} of ours fail in exactly this kind of quarter. Exhibit 1 shows the scenario result and "
            f"then what happens when each assumption is corrected: CET1 ends at {r_fail:.1f}%, below the {tgt:.0f}% target. "
            "Most of the gap is one item: losses in the held-to-maturity book that accounting keeps out of capital until we "
            "sell."
        ),
        exhibit(f"{words_l.get(n_cap, n_cap).capitalize()} Assumptions Turn a Pass Into a Fail", fig_image(_single(lambda ax: p_pass_fail(ax, cap, lp, B["cet1_target"]), h=2.9)), source=SRC_BANK),
    ]

    # ================================================================== 2. STARTING POINT
    rows = [["Market factor", "Latest", "Date", "Source"]] + [list(r) for r in M.US_DATA]
    cdt = f"{pd.Timestamp(rt['asof']):%d %b %Y}"
    extra = [["3-month Treasury bill", f"{rt['par0']['DGS3MO'] * 100:.2f}%", cdt, "Federal Reserve H.15 via FRED"], ["2-year Treasury yield", f"{rt['par0']['DGS2'] * 100:.2f}%", cdt, "Federal Reserve H.15 via FRED"], ["30-year Treasury yield", f"{rt['par0']['DGS30'] * 100:.2f}%", cdt, "Federal Reserve H.15 via FRED"]]
    k10 = [i for i, r in enumerate(rows) if r[0].startswith("10-year")][0]
    rows = rows[:k10] + extra[:2] + [rows[k10]] + extra[2:] + rows[k10 + 1 :]
    story += [
        P("Starting Point: Real US Markets Are Already Under Strain", "h2"),
        P(
            f"Every market input is real US data. The {nov['days']:.0f} trading days from 28 October to 20 November were a "
            f"preview: the Nasdaq fell {abs(nov['nasdaq_pct']):.0f}%, VIX reached {nov['vix_peak']:.0f} and credit spreads "
            "widened. The 10-year Treasury yield, which peaked "
            f"above 5.3% in October, has eased to {lev_now['UST10Y']:.2f}% on the flight to quality. The Fed hiked a "
            "quarter point in September and held at 3.75-4.00% on 28 October, with two members dissenting in favour of "
            f"another hike. The 3-month bill yields {rt['par0']['DGS3MO'] * 100:.2f}%, about "
            f"{(rt['par0']['DGS3MO'] * 100 - ff_mid) * 100:.0f}bp above the middle of the funds range, so the front end "
            "already leans toward more tightening."
        ),
        exhibit("Latest US Market Levels", rtable(rows, [2.6 * inch, 1.2 * inch, 1.2 * inch, CW - 5.0 * inch], num_from=4), source=SRC_MKT),
    ]

    # ================================================================== 3. SCENARIO VS HISTORY
    erows = [["Episode", "Trading days", "Nasdaq", "10-year yield", "WTI oil", "VIX peak"]]
    for r in ep.itertuples():
        erows.append([r.episode, f"{r.days}", f"{r.nasdaq_pct:+.0f}%", f"{r.ust10_bp:+.0f}bp", "–" if pd.isna(r.wti_pct) else f"{r.wti_pct:+.0f}%", f"{r.vix_peak:.0f}"])
    story += [
        P("Scenario Design: Severe, but Inside US History", "h2"),
        P(
            "Over one quarter, cuts to AI capex trigger a 35% fall in tech stocks. Inflation stays hot, so the Fed hikes "
            "again and long yields rise 110bp as term premium returns, and Treasuries fall with equities instead of hedging "
            "them. Credit spreads gap wider, the dollar weakens 6% as foreign investors trim US exposure, and oil falls 20%. "
            f"Each move sits inside real US experience (Exhibit 3). The equity fall matches 2022 ({y22['nasdaq_pct']:.0f}%). "
            "The credit-spread widening is large but within the range of past US credit sell-offs. "
            f"The yield rise is half of 2022's +{y22['ust10_bp']:.0f}bp. What is new is the combination: in 2008 and "
            f"2020 yields fell {abs(gfc['ust10_bp']):.0f}bp and {abs(covid['ust10_bp']):.0f}bp and cushioned the losses; "
            "here they do not."
        ),
        exhibit("Peak-to-Trough Moves in Past US Stress Episodes vs This Scenario", rtable(erows, [2.6 * inch, 0.9 * inch, 0.9 * inch, 1.0 * inch, 0.9 * inch, CW - 6.3 * inch], num_from=1, bold_last=True), source=SRC_MKT),
        exhibit("Real US History Since 2018, With the Scenario Quarter Appended", fig_image(_four(lambda axs: p_history(axs, R["levels"], R["reg"], asof))), note="Navy: real daily data to 27 November 2026. Red: the scenario quarter. Shading: VIX at or above 28.", source=SRC_MKT),
    ]

    # ================================================================== 4. RELATIONSHIPS
    ey, eu = rel["eq_vs_yield"], rel["eq_vs_usd"]
    story += [
        P("Relationships That Break Under Stress", "h2"),
        P(
            f"Most hedges are bets on a correlation. From 2000 to 2020 the one-year correlation between Nasdaq returns and "
            f"10-year yield changes averaged {ey.loc['2000':'2020'].mean():+.2f}: when stocks fell, yields fell and bonds gained, "
            f"so duration hedged equity risk. Since 2022 it has been negative {(ey.loc['2022':] < 0).mean():.0%} of the time. "
            f"Yields used to fall {R['beta_pre']:.1f}bp for each 1% fall in the Nasdaq; since 2022 they have risen "
            f"{-R['beta_post']:.1f}bp. Our long-duration book and our clients' 60/40 portfolios therefore lose on both legs. "
            f"The dollar is the next hedge at risk. Its correlation with US stocks averaged {eu.loc['2010':'2024'].mean():+.2f} "
            f"from 2010 to 2024, so it usually rose in a sell-off, but it weakened to {eu.loc['2025':].mean():+.2f} in 2025–26, "
            "and our scenario assumes it breaks, with the dollar falling 6% alongside stocks. Credit hedges still work, because "
            "equities and credit spreads move together in stress, but they are priced off spreads that are already widening "
            "when you need them."
        ),
        exhibit("Treasuries Stopped Hedging Equities in 2022; the Dollar's Hedge Is Weakening", fig_image(pair(lambda a: p_rel(a, rel, "eq_vs_yield", "Nasdaq Returns vs 10-Year Yield Changes (1-Year)"), lambda b: p_rel(b, rel, "eq_vs_usd", "Nasdaq Returns vs Dollar Index Changes (1-Year)"))), note="Red: the hedge fails (yields rise, or the dollar falls, when stocks fall). Blue: the hedge works.", source=SRC_MKT),
        P("Four other links decide how this scenario plays out, and none shows up in a factor correlation matrix:"),
        P(
            "<b>Margin feeds the sell-off:</b> Clearing houses raise initial margin as volatility rises, and so do we with "
            f"clients. Helix, long $800mm of tech through a total return swap with us, faces a ${helix['stressed_MtM0_mm']:,.0f}mm "
            f"call overnight against ${hcp['im'] / 1e6:,.0f}mm of margin. Meeting it means selling the same stocks that are "
            "falling, which is why its default probability and our exposure rise together (before the shock, wrong-way "
            f"risk alone makes its CVA {helix['base_WWR_ratio']:.2f} times the independent estimate)."
        ),
        P("<b>Private-credit marks lag:</b> BDC and private-loan marks are appraisal-based and move a quarter or more after public spreads. Collateral we hold against Northbridge looks safer than it is, and gated redemptions remove the exit buyers count on."),
        P("<b>Deposits are a rate position, and they can leave:</b> They offset our bond duration only while depositors stay and accept low rates (next section)."),
        P("<b>Our own rating is a market factor:</b> A one-notch downgrade triggers collateral under our CSAs just when funding markets are tightest."),
    ]

    # ================================================================== 5. INTEREST-RATE RISK
    shp = rt["shift_at"]
    story += [
        P("Interest-Rate Risk: Our Duration Is Longer Than It Looks", "h2"),
        P(
            f"We fit a Nelson-Siegel-Svensson curve to all 11 Treasury maturities on {pd.Timestamp(rt['asof']):%d %B} "
            f"(average fitting error {rt['nss_rmse_bp']:.1f}bp) and value every banking-book cash flow on it. The scenario "
            f"moves the curve as a bear steepener: +{shp[0.25]:.0f}bp at 3 months, +{shp[2.0]:.0f}bp at 2 years, "
            f"+{shp[10.0]:.0f}bp at 10 years and +{shp[30.0]:.0f}bp at 30 years, built from the Basel short- and long-rate "
            f"shapes. To check it is plausible, we ran a principal-component analysis on {pc['n_days']:,} days of real curve "
            f"moves: level explains {pc['explained'][0]:.0%} of the variance, slope {pc['explained'][1]:.0%} and curvature "
            f"{pc['explained'][2]:.0%}. Measured against every overlapping quarter since 1990, the scenario's move is larger "
            f"than {pl['pct']:.0%} of them, about one quarter in {1 / (1 - pl['pct']):.0f}. It is a {pl['level_sd']:.1f} "
            "standard-deviation level shift with little twist, and the closest real quarter is the one that began in "
            f"{pd.Timestamp(pl['analog_date']):%B %Y}."
        ),
        exhibit(f"The Scenario Is a Bear Steepener of a Size Seen About Once Every {1 / (1 - pl['pct']) / 4:.0f} Years", fig_image(pair(lambda a: p_curve(a, rt, curve_df), lambda b: p_pca(b, rt))), source=SRC_MKT),
        P(
            "Exhibit 7 shows where the duration sits. Available-for-sale (AFS) and held-to-maturity (HTM) securities and "
            "fixed-rate mortgages lose value at the 5- to 10-year points. Long-term debt and core deposits offset part of "
            "that at the long end, but deposits give most of it back at 3 months (the deposit bar in Exhibit 7). When short "
            "rates rise, deposit rates follow, and that raises the cost of our cheapest funding for its whole "
            "behavioural life. From 1 to 30 years deposits offset "
            f"${abs(dep_krd_long):.1f}mm of the ${abs(sec_krd):.1f}mm per bp that securities and loans carry; at 3 months "
            f"they take ${abs(dep_krd_3m):.1f}mm back. Under the six standard shocks, a parallel rise of 200bp costs "
            f"{abs(pu):.0f}% of CET1 in economic value, "
            "against the 15% supervisory outlier line. Mortgage bonds bought in 2020–21 trade at "
            f"{leg['price0']:.0f} and prepay only {leg['cpr0']:.1%} a year, so their duration stays near {leg['dur0']:.1f} "
            f"years; bonds bought since 2024 extend from {new['dur0']:.1f} to {new['dur_s']:.1f} years as prepayments slow. "
            "The AFS hedge, "
            f"${rt['hedge_N']:.1f}bn of pay-fixed swaps, cuts the scenario's AFS loss from "
            f"${rt['afs_unhedged_loss'] * 1e3:,.0f}mm to ${rt['afs_loss'] * 1e3:,.0f}mm."
        ),
        exhibit(f"A Parallel +200bp Shock Costs {abs(pu):.0f}% of CET1; Duration Sits in Securities and Mortgages", fig_image(pair(lambda a: p_krd(a, rt), lambda b: p_irrbb(b, rt, cet1_0), ratio=(1.15, 1))), source=SRC_BANK),
        P(
            "<b>Deposits drive the result:</b> Our planning models hold deposit betas fixed. In 2022–23 betas rose sharply as "
            "rates moved through 3–4%, and balances moved to money-market funds as the gap between market and deposit rates "
            "widened. With deposits modelled that way, the scenario's loss of economic value rises from "
            f"${abs(rt['deve_static']) * 1e3:,.0f}mm to ${abs(rt['deve']) * 1e3:,.0f}mm. Over 12 months, net interest income "
            f"moves by {sd(nii_dyn)} instead of the {sd(nii_sta)} the static model shows (Exhibit 8). Simulating 4,000 "
            "curves from a Diebold-Li model of monthly yields since 1990 puts the 1-in-100 12-month change in net interest "
            f"income at {sd(np.percentile(ear, 1))}. On the same simulated curves, the 1-in-100 three-month loss of "
            f"economic value is ${abs(np.percentile(evar, 1)):,.0f}mm, less than the scenario's "
            f"${abs(rt['deve']) * 1e3:,.0f}mm. For the balance sheet, this scenario is beyond a 1-in-100 quarter. That is "
            f"not a contradiction of the one-in-{1 / (1 - pl['pct']):.0f} figure above: that one counts curve moves this large in "
            f"any direction, while a rise in the level of rates this large has happened in about one quarter in "
            f"{1 / lvl_freq:.0f} since 1990, and it is the direction our balance sheet is most exposed to. The simulation makes "
            f"such a rise rarer still, because it pulls rates back toward their 1990–2026 average of {lr_level:.1f}% from today's "
            f"higher level, and the scenario also widens spreads on our corporate bonds, about ${spread_mm:,.0f}mm that a "
            "rate-only simulation leaves out."
        ),
        exhibit("Behavioural Deposits Turn a Small Gain in Net Interest Income Into a Loss", fig_image(pair(lambda a: p_nii(a, rt), lambda b: p_ear(b, rt))), source=SRC_MIX),
    ]

    # ================================================================== 6. WHERE LOSSES COME FROM
    story += [
        P("Where the Losses Come From", "h2"),
        P(
            f"The loan book costs ${loan_loss:,.0f}mm and the trading book ${trade_loss:,.0f}mm. The loan figure is the increase "
            f"in one-year expected loss over the ${R['l_g'].mean() / 1e6:,.0f}mm we expect in a normal year (the scenario's total "
            f"expected loss is ${R['l_c'].mean() / 1e6:,.0f}mm). Sector credit shocks are "
            "estimated by regressing each sector's credit conditions on real US market moves. Software/Tech and Private Credit "
            f"carry the largest default-probability multiples ({sw.loc['Software/Tech', 'PD_multiple']:.1f}x and "
            f"{sw.loc['Private Credit/BDC', 'PD_multiple']:.1f}x). In the trading book, long tech inventory and sold index puts "
            "lose together, and the Treasuries we hold add to losses. The AFS portfolio costs a further "
            f"${afs_loss:,.0f}mm through capital, and a Helix default during the shock would cost ${jtd_loss:,.0f}mm."
        ),
        exhibit("Credit Losses Concentrate in Software/Tech and Private Credit; Trading Losses in Tech and Sold Puts", fig_image(pair(lambda a: p_sector_loss(a, sec_df), lambda b: p_trading(b, comps))), source=SRC_BANK),
    ]

    # ================================================================== 7. TRANSACTION COSTS
    story += [
        P("Transaction Costs and Liquidity: Exits Cost More When You Need Them", "h2"),
        P(
            "We model the cost of exiting each position as half the bid-ask spread plus market impact, which grows with "
            "the square root of trade size relative to daily volume. Trades are capped at 20% of daily volume. In stress, "
            "spreads widen four to five times (in line with March 2020), daily volume halves, and volatility is taken from "
            f"real US stress days with VIX at or above 28. Exiting the whole trading book costs ${tc_c:.1f}mm in normal markets "
            f"and ${tc_s:.1f}mm in stress. High-yield bonds are the bottleneck: {hy_tc['stress_mm'] / hy_tc['size_mm'] * 1e4:.0f}bp "
            f"and {hy_tc['stress_days']:.0f} trading days to exit, during which the position can move "
            f"${hy_tc['stress_timing_risk_mm']:.0f}mm (one standard deviation)."
        ),
        P(
            "The larger cost is timing. Exhibit 10 compares each management action taken now with the same action taken "
            "after the shock, net of transaction costs. A rate hedge added after yields rise protects nothing. Loan sales in "
            "stress clear only half the target, at a 6-point discount, so their net benefit disappears. Taken now, the five "
            f"actions add {now_total:.2f} points of CET1; taken after the shock, {late_total:.2f}. The buyback pause is the "
            "only lever that keeps its value, because it retains capital rather than trading in a stressed market."
        ),
        exhibit("Exit Costs Multiply in Stress, and Most Actions Lose Their Value If Taken Late", fig_image(pair(lambda a: p_tcost(a, tc), lambda b: p_actions(b, acts))), source=SRC_BANK),
    ]

    # ================================================================== 8. LOOPHOLES AND CAPITAL PATH
    lrows = [["What we assume", "What happens in stress", "CET1 (pp)", "Liquidity ($bn)", "Economic capital ($mm)"]]
    for r in lp.itertuples():
        lrows.append([r.assumption, r.reality, "–" if abs(r.cet1_pp) < 1e-9 else sg(r.cet1_pp), "–" if abs(r.liquidity_bn) < 1e-9 else f"{r.liquidity_bn:+.1f}", "–" if abs(r.econ_capital_mm) < 1e-9 else f"+{r.econ_capital_mm:,.0f}"])
    lrows.append(["All of the above", f"CET1 {r_fail:.1f}% vs {tgt:.0f}% target; liquidity cover {R['cov_fail']:.1f}x", f"{lp['cet1_pp'].sum():+.2f}", f"{lp['liquidity_bn'].sum():+.1f}", f"+{lp['econ_capital_mm'].sum():,.0f}"])
    n_liq, n_econ = int((lp.liquidity_bn.abs() > 1e-9).sum()), int((lp.econ_capital_mm.abs() > 1e-9).sum())
    ja = cp["ratio_a"].idxmin()
    story += [
        P("Loopholes That Close in Stress", "h2"),
        P(
            "These are the assumptions most stress tests leave unexamined. Each one is reasonable in normal markets and fails "
            "precisely when the scenario arrives. We quantify each on top of the scenario result. The held-to-maturity line "
            "is the largest. Selling even one HTM bond reclassifies the whole book, so its full unrealised loss, "
            f"${htm_scen / 1e3:.1f}bn after the scenario, reaches capital at once. The same loss also becomes binding if "
            "unrealised losses are brought into regulatory capital, and depositors and rating agencies already look through "
            "to it, as the 2023 runs showed."
        ),
        exhibit(f"{words_l.get(len(lp), len(lp)).capitalize()} Assumptions That Fail in Stress: {words_l.get(n_cap, n_cap).capitalize()} Hit Capital, {words_l.get(n_liq, n_liq).capitalize()} Hit Liquidity, {('One' if n_econ == 1 else words_l.get(n_econ, n_econ).capitalize())} Raises Economic Capital", rtable(lrows, [2.15 * inch, 2.6 * inch, 0.7 * inch, 0.8 * inch, CW - 6.25 * inch], num_from=2, bold_last=True), note="Acting late is not on this list: the scenario result already assumes no management actions, so timing changes what the actions are worth (Exhibit 10), not the scenario result.", source=SRC_MIX),
        P(
            "<b>Capital over nine quarters:</b> The shock quarter is the low point if nothing else goes wrong (Exhibit 12). "
            "From the second quarter, net interest income follows behavioural deposits and a Fed that holds, then cuts. "
            f"Year-two credit losses add ${R['el2'] * 1e3:,.0f}mm with sector factors at "
            f"{B['year2_z_share']:.0%} of the first-year shock. AFS bonds pull back toward par, and dividends and buybacks "
            f"continue. CET1 is {cp['ratio_a'].iloc[-1]:.1f}% by Q9. If the loopholes hit in the shock quarter, CET1 starts "
            f"at {cp['ratio_c'].iloc[0]:.1f}%. It is back at target only in "
            + (f"Q{q_back}" if q_back else "more than nine quarters")
            + f", and only with buybacks stopped throughout. In this scenario the risk is not the shock alone but losing close to two years of capital flexibility."
        ),
        exhibit(
            ("If the Loopholes Hit, Capital Takes " + (f"{q_back - 1} Quarters" if q_back else "More Than Two Years") + " to Rebuild"),
            fig_image(pair(lambda a: p_cap_path(a, cp, B["cet1_target"]), lambda b: p_cap_sources(b, cp, tax), ratio=(1.15, 1))),
            note="Q1 is the scenario-quarter bridge (Exhibit 1). From Q2: behavioural deposits, year-two credit losses, AFS pull to par, dividends and buybacks; distributions start in Q2.",
            source=SRC_MIX,
        ),
    ]

    # ================================================================== 9. MODEL PERFORMANCE
    story += [
        P("Our Risk Models on Real US History", "h2"),
        P(
            "We backtested four VaR models day by day on real US market moves from late 2018, including the COVID crash, the "
            "2022 rates shock and November 2026. Each model faces two tests. The Kupiec test asks whether the number of "
            "breaches is right. The Christoffersen test asks whether the breaches are independent or bunch together. If a "
            f"model is correct, breaches over {T_bt:,} days follow a binomial distribution with a mean of {exp_bt:.0f} and a "
            f"standard deviation of {sd_bt:.1f}, so the Kupiec test rejects only counts outside {band_lo}–{band_hi}."
        ),
        P(
            f"Age-weighted historical simulation had {int(brw['exceptions'])} breaches. That is above the {exp_bt:.0f} expected "
            "but inside the band, so the excess is within sampling noise and it passes the count test (p = "
            f"{brw['kupiec_p']:.2f}). It fails the clustering test (p = {brw['christoffersen_p']:.2f}): it reacts too slowly "
            "when volatility jumps, so its breaches arrive in runs. GARCH-filtered simulation has the opposite profile, with "
            f"independent breaches (p = {fhs['christoffersen_p']:.2f}) but too many of them ({int(fhs['exceptions'])}, p = "
            f"{fhs['kupiec_p']:.2f}). "
            + ("No model passes both tests. " if not both else f"Only {', '.join(nice[m] for m in both)} passes both. ")
            + "We propose GARCH-filtered VaR with a stressed-volatility floor as the official measure. In the bank's synthetic "
            f"ten-year default history, B-rated borrowers defaulted at {b_row['observed_DR'] * 100:.1f}% a year against a "
            f"modelled {b_row['model_PD'] * 100:.1f}%; the history is built with the B grade's true default rate set above the "
            "model's, to test whether validation catches it, and only the B grade fails. Market "
            f"and credit losses simulated together are {joint['rho_pearson']:.2f} correlated, so they diversify by "
            f"{joint['divers']:.0f}%, not the {agg[0]['diversification_pct']:.0f}% assumed."
        ),
        exhibit(
            "No VaR Model Passes Both Tests on Real US Data; Breaches Cluster in COVID and 2022",
            fig_image(pair(lambda a: p_backtest(a, R["dates_bt"][: -M.N_STRESS], R["pnl_bt"][: -M.N_STRESS], {m: {"VaR99": R["res"][m]["VaR99"][: -M.N_STRESS]} for m in M.MODELS}, asof), lambda b: p_breaches(b, bt), ratio=(1.45, 1))),
            note=f"Count test: Kupiec unconditional coverage; cluster test: Christoffersen independence; 5% level. Shaded band: breach counts the count test does not reject ({band_lo}–{band_hi}).",
            source=SRC_BANK,
        ),
    ]

    # ================================================================== 10. RECOMMENDATIONS
    arows = [["Action", "Owner", "CET1 if done now (pp)", "If done after shock (pp)"]]
    for r in acts.itertuples():
        arows.append([r.action.replace("->", "→"), r.owner, sg(r.net_now_pp), sg(r.net_stress_pp)])
    arows += [["Close the loopholes: plan capital on a fair-value basis including HTM, model behavioural deposit betas and outflows, recalibrate B-rated PDs, aggregate risk jointly, add fast-run, CCP-margin and downgrade buffers", "Chief Risk Officer / Treasurer", "–", "–"], ["Total, five actions", "", sg(now_total), sg(late_total)]]
    story += [
        P("Recommendations: Act Before the Shock", "h2"),
        P(
            f"Taken now, the five actions lift the stressed CET1 ratio to {r1 + now_total:.1f}%, covering "
            f"{now_total / -lp['cet1_pp'].sum() * 100:.0f}% of the loophole gap. Taken after the shock they are worth "
            f"{late_total:.2f} points, and most of that is the buyback pause. The rest of the gap has to be closed by "
            "policy. Capital plans should be built on fair value, including the HTM book. Rate risk should be measured with "
            "behavioural deposits. Hedges should be added while markets are liquid."
        ),
        exhibit("Recommended Actions, Net of Transaction Costs and Tax", rtable(arows, [3.55 * inch, 1.35 * inch, 1.2 * inch, CW - 6.1 * inch], num_from=2, bold_last=True), source=SRC_BANK),
    ]

    # ================================================================== APPENDIX
    # ================================================================== APPENDIX A
    cpd = cp_df.set_index("counterparty")
    desc = {k: v["desc"] for k, v in M.COUNTERPARTIES.items()}
    cprows = [["Counterparty and trade", "Peak PFE, base ($mm)", "CDS bp, base → stress", "Owed to us after shock ($mm)", "PFE in close-out ($mm)", "CVA ($mm), base → stress"]]
    for name, r in cpd.iterrows():
        cprows.append([f"<b>{name}</b><br/>{desc[name]}", f"{r['base_PeakPFE_mm']:.0f}", f"{M.COUNTERPARTIES[name]['cds']:.0f} → {r['stressed_CDS_bp']:.0f}", f"{r['stressed_MtM0_mm']:+.0f}", f"{r['stressed_PFE_at_MPOR_mm']:.0f}", f"{r['base_CVA_mm']:.2f} → {r['stressed_CVA_mm']:.2f}"])
    cva_b, cva_s = cpd["base_CVA_mm"].round(2).sum(), cpd["stressed_CVA_mm"].round(2).sum()
    perm, vert, nb_, hx = cpd.loc["Permian Basin Energy"], cpd.loc["Vertex SaaS Holdings"], cpd.loc["Northbridge Direct Lending BDC"], cpd.loc["Helix Macro Fund"]
    mer = pd.DataFrame(R["mer"]).set_index("name")
    mv, mp = mer.loc["Vertex SaaS Holdings"], mer.loc["Permian Basin Energy"]
    bpf = lambda v: f"{v:,.1f}bp" if v < 10 else f"{v:,.0f}bp"
    merrows = [["Borrower", "Distance to default, base → stress", "Merton 1-year PD, base → stress", "CDS-implied 1-year PD, base → stress", "Asset volatility, base → stress"]]
    for n_, r in mer.iterrows():
        merrows.append([n_, f"{r['DD_base']:.2f} → {r['DD_stress']:.2f}", f"{bpf(r['PD_base_bp'])} → {bpf(r['PD_stress_bp'])}", f"{cpd.loc[n_, 'base_PD1y_pct']:.1f}% → {cpd.loc[n_, 'stressed_PD1y_pct']:.1f}%", f"{r['asset_vol_base']:.0%} → {r['asset_vol_stress']:.0%}"])
    lg, lt, lc = R["l_g"] / 1e6, R["l_t"] / 1e6, R["l_c"] / 1e6
    evt, comp = R["evt"], R["comp"]
    cs = comp.sort_values(ascending=False) / comp.sum() * 100
    rs_rows = [["Factor", "Reverse stress (most likely $750mm loss)", "Designed scenario"]]
    fac_names = {"TECH_EQ": "Tech equities", "BROAD_EQ": "Broad equities", "UST10Y": "10-year Treasury", "IG_OAS": "IG spread", "HY_OAS": "HY spread", "USD": "US dollar", "WTI": "WTI oil", "EQ_VOL": "Equity volatility"}
    for f_, u_, v_, s_ in zip(M.FACTORS, M.F_UNIT, R["x_rs"], M.SCENARIO["shocks"]):
        fmt = (lambda z: f"{np.expm1(z) * 100:+.0f}%") if u_ == "log-ret" else (lambda z, u_=u_: f"{z:+.0f} {u_.replace('vol pts', 'pts')}")
        rs_rows.append([fac_names.get(f_, f_), fmt(v_), fmt(s_)])
    rs_p = M.stats.norm.sf(R["dist"])
    app_b = [Spacer(1, 14), P("Appendix B: Counterparty Credit Risk and Additional Analysis", "h2plain"),
              P("B.1 Counterparty credit risk", "h2"),
              P(f"We simulate each derivative counterparty on 5,000 market paths over two years, on a weekly grid, with each CSA's threshold, initial margin and a 10-day close-out period. Exposure is measured as expected exposure (EE) and 97.5% potential future exposure (PFE). Credit valuation adjustment (CVA) uses default probabilities implied by each counterparty's CDS, and wrong-way risk is modelled by letting default intensity rise with the market factor that drives the exposure. The stressed run starts from the post-shock market with stressed volatilities and correlations, and stressed CDS spreads come from each counterparty's sector credit factor in the scenario."),
              P(f"The headline is that CVA understates the danger. Total CVA rises only from ${cva_b:.2f}mm to ${cva_s:.2f}mm, because the shock moves several trades in the counterparties' favour: rates rise for the clients that pay fixed, oil falls for the producer that sold it forward, and the dollar falls for the pension fund buying euros. Our exposure to them shrinks just as their credit weakens. Two names break that pattern, and they are the ones to manage."),
              P(f"<b>Helix Macro Fund</b> is wrong-way risk in its purest form: the shock that weakens it is the same shock that makes it owe us ${hx['stressed_MtM0_mm']:,.0f}mm, and in a 10-day close-out exposure reaches ${hx['stressed_PFE_at_MPOR_mm']:,.0f}mm against ${M.COUNTERPARTIES['Helix Macro Fund']['im'] / 1e6:.0f}mm of margin. <b>Northbridge Direct Lending</b> is the same pattern on a smaller scale: its CDS widens to {nb_['stressed_CDS_bp']:.0f}bp while it owes us ${nb_['stressed_MtM0_mm']:.0f}mm on a financing swap backed by loans that are marked late."),
              P(f"<b>Permian Basin Energy</b> is the hidden one. Its oil swap is uncollateralised and carries the largest base-case PFE of any counterparty (${perm['base_PeakPFE_mm']:.0f}mm). The scenario moves the trade in Permian's favour, so exposure falls today, but a rebound in oil would rebuild that exposure to a borrower whose market-implied default probability has risen from {perm['base_PD1y_pct']:.1f}% to {perm['stressed_PD1y_pct']:.1f}% a year (from its CDS, Exhibit B3). Vertex SaaS is the reverse: its CDS-implied default probability rises from {vert['base_PD1y_pct']:.1f}% to {vert['stressed_PD1y_pct']:.1f}%, but our uncollateralised swap with it moves against Vertex, so the risk sits in its loans, not its derivatives."),
              exhibit("Counterparty Exposure and CVA, Base vs Stressed", rtable(cprows, [2.75 * inch, 0.8 * inch, 0.95 * inch, 0.95 * inch, 0.8 * inch, CW - 6.25 * inch], num_from=1), note="Owed to us after shock: positive means the counterparty owes us. PFE in close-out: 97.5% exposure over the margin period of risk.", source=SRC_BANK, label="B1"),
              exhibit("Exposure Profiles: Expected and Potential Future Exposure, Base vs Stressed", model_fig(lambda: M.chart_pfe(R["profiles"]), h=4.1, titles="keep"), note="Solid lines: 97.5% PFE; dashed lines: expected exposure. Navy: base case; red: stressed, starting from the post-shock market.", source=SRC_BANK, label="B2"),
              P(f"A structural cross-check with the Merton model confirms the direction for the two corporate counterparties. Falling equity values and rising volatility cut Vertex's distance to default from {mv['DD_base']:.1f} to {mv['DD_stress']:.1f} standard deviations and Permian's from {mp['DD_base']:.1f} to {mp['DD_stress']:.1f}. We use Merton for direction only. Its default probabilities come from equity value and volatility alone and sit far from what credit markets price: before the shock it gives Permian {bpf(mp['PD_base_bp'])} a year, while Permian's {M.COUNTERPARTIES['Permian Basin Energy']['cds']:.0f}bp CDS implies about {perm['base_PD1y_pct']:.1f}%. For levels, we use the CDS-implied figures."),
              exhibit("Merton Model: Distance to Default and Default Probability", rtable(merrows, [1.7 * inch, 1.45 * inch, 1.45 * inch, 1.45 * inch, CW - 6.05 * inch], num_from=1), source=SRC_BANK, label="B3"),
              P("B.2 Loan-book loss distributions", "h2"),
              P(f"Exhibit B4 shows one-year loan-book losses from 50,000 simulations. The Gaussian and t-copula models have almost the same expected loss (${lg.mean():,.0f}mm and ${lt.mean():,.0f}mm), but the t copula lets defaults cluster, so its 1-in-1,000 loss is ${np.quantile(lt, 0.999):,.0f}mm against ${np.quantile(lg, 0.999):,.0f}mm. Choosing the Gaussian model would halve the capital we hold for the tail. The scenario curve is the same book with sector factors fixed at their stressed values: the whole distribution shifts right, with an expected loss of ${lc.mean():,.0f}mm and a 99th percentile of ${np.quantile(lc, 0.99):,.0f}mm. The ${lc.mean() - lg.mean():,.0f}mm loan loss in the capital bridge is the difference between that expected loss and the ${lg.mean():,.0f}mm we expect in a normal year; both are one-year figures including rating migration."),
              exhibit("Loan-Book Losses: Fat Tails in Normal Times, a Shifted Distribution in the Scenario", model_fig(lambda: M.chart_credit(R["l_g"], R["l_t"], R["l_c"]), h=2.3, ylabel="Probability density (log scale)"), note="Log scale. Losses include rating migration as well as default.", source=SRC_BANK, label="B4"),
              P("B.3 Market-risk tail and concentration", "h2"),
              P(f"Fitting a generalised Pareto distribution to the largest daily losses gives a tail index of {evt['xi']:.2f}. Any value above zero means a fat tail; at this level, losses well beyond today's VaR are far more likely than a normal distribution implies (Exhibit B5, left). The Euler breakdown of VaR (right) shows the book is concentrated in one bet: tech equities, broad equities and equity volatility each contribute about a third of VaR ({cs[['TECH_EQ', 'BROAD_EQ', 'EQ_VOL']].sum():.0f}% together), credit spreads add {cs[['IG_OAS', 'HY_OAS']].sum():.0f}%, and Treasuries, oil and the dollar take {abs(cs[cs < 0].sum()):.0f}% back off."),
              exhibit("Tail Fit of Daily Losses, and Where VaR Comes From", Table([[model_fig(lambda: M.chart_evt(evt), w=3.55, h=2.25, titles=[f"Tail of Daily Losses, 1,000 Days to {pd.Timestamp(asof):%d %b %Y}"]), model_fig(lambda: M.chart_cvar(comp), w=3.55, h=2.25, titles=[f"Contribution to 1-Day 99% VaR, {pd.Timestamp(asof):%d %b %Y}"])]], colWidths=[CW / 2, CW / 2], hAlign="LEFT", style=TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")])), source=SRC_BANK, label="B5"),
              P("B.4 Reverse stress test", "h2"),
              P(f"Working backwards, we searched for the most likely quarter, under stress-period correlations, that costs the trading book $750mm. It is not our designed scenario. It is a deeper equity crash with volatility doubling and yields falling (Exhibit B6), roughly a 1-in-{float(f"{1 / rs_p:.1g}"):,.0f} quarter. The book's real vulnerability is equity and volatility. The rate shock in our scenario hurts the bank through its balance sheet, not through the trading book, which is why the two views need to be read together."),
              exhibit("Reverse Stress Test vs the Designed Scenario", rtable(rs_rows, [2.2 * inch, 2.6 * inch, CW - 4.8 * inch], num_from=1), source=SRC_BANK, label="B6")]

    story += [PageBreak(), P("Appendix A: Data, Methodology and Key Assumptions", "h2plain")]
    meth = [
        ["Area", "Approach"],
        ["Market data (real)", "Daily US data to 27 Nov 2026: Nasdaq Composite, S&P 500 (10 years), Treasury constant-maturity yields at 11 maturities from 1 month to 30 years, Fed broad dollar index, WTI spot, VIX. Each series was cross-checked against independent copies and against published values. Credit spreads (ICE BofA US Corporate and High Yield OAS) are used only to calibrate the model and are not reproduced in this report; FRED now shows only the last three years of these series, and the longer history comes from an archived earlier FRED download."],
        ["Institution (synthetic)", "A $100bn universal bank: balance sheet, trading book, six counterparties, 300-loan book, securities portfolios, deposits, funding, hedges, capital and earnings are illustrative."],
        ["Scenario path", "Moves are specified for the quarter; daily noise uses the covariance of real US stress days (VIX ≥ 28) and is bridged to the scenario totals. The curve shift uses Basel short and long shapes fitted to the 3-month and 10-year moves, then fades over nine quarters."],
        ["Interest-rate risk", "Nelson-Siegel-Svensson zero curve fitted to par yields; PCA of daily curve changes and a Mahalanobis plausibility test against quarterly moves since 1990; Diebold-Li factors with a VAR(1) and bootstrapped residuals for Monte Carlo. Cash-flow EVE with key-rate durations, the six Basel IRRBB shocks and agency MBS with a prepayment S-curve; NII by quarter with reinvestment at the curve of the day, level-dependent lagged deposit betas and rate-driven deposit outflows."],
        ["Market risk", "Historical, age-weighted, EWMA and GARCH-filtered VaR; EVT; t-copula Monte Carlo; stressed VaR; backtests (Kupiec, Christoffersen, Acerbi-Szekely) on real P&amp;L from late 2018."],
        ["Credit risk", "Sector credit factors regressed on real market factors; CreditMetrics migration and default with Gaussian and t copulas; counterparty exposure simulation with margin terms, CVA and wrong-way risk."],
        ["Transaction costs", "Half bid-ask spread plus square-root market impact (coefficient 0.8) at 20% of daily volume; stress: spreads x4–5, volume halved, volatility from real stress days; loan sales at a 0.75-point (normal) or 6-point (stress) discount, half executable in stress."],
        ["Capital and liquidity", "Shock-quarter CET1 bridge with 21% tax and 7% RWA inflation, AFS revaluation through capital and static deposit betas (the bank's own model); nine-quarter path with behavioural deposits, year-two credit losses, AFS pull to par, dividends and buybacks; 30-day liquidity stress with deposit run-off, wholesale maturities, credit-line draws and collateral calls."],
    ]
    res_df, mr_df = residual_table(R), model_risk_table(R)
    tot_in, tot_res = res_df["inherent_mm"].sum(), res_df["residual_mm"].sum()
    top = res_df.sort_values("residual_mm", ascending=False).iloc[:2]
    lp_cap = -lp["cet1_pp"].sum()
    rrows = [["Risk", "Mitigant", "Why it remains", "Before ($mm)", "Residual ($mm)", "Left"]]
    for r in res_df.itertuples():
        rrows.append([r.risk, r.mitigant, r.driver, f"{r.inherent_mm:,.0f}", f"{r.residual_mm:,.0f}", f"{r.remaining_pct:.0f}%"])
    rrows.append(["Total", "", "", f"{tot_in:,.0f}", f"{tot_res:,.0f}", f"{tot_res / tot_in * 100:.0f}%"])
    short_r = {"AFS bonds: interest-rate risk": "the rate risk in the AFS portfolio", "Equity and volatility (tech, index, sold puts)": "the equity and volatility book", "Software/Tech and private-credit loans": "the Software/Tech and private-credit loans", "Helix default during the shock": "a Helix default", "AFS bonds: credit-spread risk": "the spread risk in the AFS portfolio", "Trading book: high-yield credit": "high-yield credit in the trading book"}
    mrows = [["Measure", "Range across reasonable models", "High / low"]] + [[r.measure, r.range, f"{r.high_to_low:.1f}x"] for r in mr_df.itertuples()]
    app_c = [Spacer(1, 14), P("Appendix C: Understanding Residual Risk", "h2plain"),
             P("C.1 What residual risk is", "h2"),
             P("Residual risk is what is left after hedges, collateral and management actions have done their work. Boards usually see gross risk, or risk net of hedges as if every hedge were perfect. In stress the gap between the two is where losses come from, and it has three sources. Hedges cover only part of the exposure, or a related instrument rather than the exact one (basis risk). Some dimensions of a risk have no hedge at all. And actions that look effective on paper cannot be fully executed once markets are stressed."),
             P("C.2 Residual risk in this scenario", "h2"),
             P(f"Exhibit C1 sets each major scenario risk against its mitigant. Across these six risks the combined loss before mitigation is ${tot_in:,.0f}mm pre-tax, counting the AFS bonds before any hedge; it is a sum of selected risks, not the scenario loss. With the existing hedges and every recommended action taken now, including raising the AFS hedge to 60%, ${tot_res:,.0f}mm of it remains, {tot_res / tot_in * 100:.0f}%. The largest residuals are {short_r[top.iloc[0]['risk']]} (${top.iloc[0]['residual_mm']:,.0f}mm) and {short_r[top.iloc[1]['risk']]} (${top.iloc[1]['residual_mm']:,.0f}mm). Even at 60%, the AFS swap hedge removes only {res_df.iloc[0]['mitigation_mm'] / res_df.iloc[0]['inherent_mm']:.0%} of the rate loss and none of the spread loss. The CDX hedge offsets less than half of the high-yield loss because index and cash bonds diverge in stress. Even with higher margin, a Helix default still costs money, because the close-out takes ten days in a falling market. On capital, the recommended actions close {now_total:.2f} of the {lp_cap:.2f} points opened by the loopholes, leaving {lp_cap - now_total:.2f} points that only policy changes can address. Each residual comes from rerunning the scenario with the mitigant in place on the same random draws. Expected losses fall in line with the size of a cut, but tails do not: selling 30% of the Software/Tech and private-credit loans moves the loan book's 99th-percentile scenario loss only from ${R['loan_tail']['q99_before']:,.0f}mm to ${R['loan_tail']['q99_after']:,.0f}mm."),
             exhibit("Most of the Scenario Loss Survives Hedges and Actions", fig_image(_single(lambda ax: p_residual(ax, res_df), h=2.1)), source=SRC_BANK, label="C1"),
             exhibit("Inherent and Residual Risk by Source", rtable(rrows, [1.75 * inch, 1.75 * inch, CW - 5.4 * inch, 0.7 * inch, 0.75 * inch, 0.45 * inch], num_from=3, bold_last=True), note="Mitigation shown for actions taken now; taken after the shock most of it is lost (Exhibit 10).", source=SRC_BANK, label="C2"),
             P("C.3 Model risk: the residual inside the numbers", "h2"),
             P(f"A second kind of residual risk sits in the measurement itself. Exhibit C3 shows how far key numbers move across choices a reasonable modeller could make. Daily VaR ranges {mr_df.iloc[0]['high_to_low']:.1f}-fold across methods, and the loan book's 1-in-1,000 loss nearly doubles if defaults are allowed to cluster. Deposit behaviour doubles the loss of economic value. None of these choices is wrong on its own, but limits and capital set on the low end of each range carry hidden risk."),
             exhibit("How Far Key Numbers Move Across Reasonable Models", rtable(mrows, [2.2 * inch, 3.9 * inch, CW - 6.1 * inch], num_from=2), source=SRC_BANK, label="C3"),
             P("C.4 What we propose", "h2"),
             P("Report and limit residual risk, not gross or hedged-as-perfect risk. For every major hedge, state the share of risk left after it and the basis it relies on. Set capital and limits on the upper end of the model ranges in Exhibit C3 until the model weaknesses identified in this report are fixed. And track residual risk over time: a rising residual with flat gross risk means our hedges are getting worse.")]
    story += [rtable(meth, [1.5 * inch, CW - 1.5 * inch], num_from=9)] + app_b + app_c
    story += [
        Spacer(1, 12),
        P("Disclosure Appendix", "h2plain"),
        P("Nature of this report", "disc_h"),
        P(f"This report is an illustrative exercise. {FIRM} and all named counterparties are fictional, and the institution's balance sheet and portfolios are synthetic. Market data are real US data from public sources. The report is not a forecast and is not investment, legal, accounting, tax or regulatory advice.", "disc"),
        P("Data sources", "disc_h"),
        P(
            "Federal Reserve Economic Data (FRED): Treasury constant-maturity yields from 1 month to 30 years (Federal Reserve "
            "H.15), nominal broad dollar index (H.10), Nasdaq Composite and S&amp;P 500. Cboe VIX. US Energy Information "
            "Administration WTI spot. Federal Reserve FOMC statement of 28 October 2026. ICE BofA credit-spread indices (ICE "
            "Data Indices, LLC) are used only to calibrate the model; no ICE index values or histories are shown in this report.",
            "disc",
        ),
        P("Prepared by", "disc_h"),
        P("Hardik Trehan (independent project).", "disc"),
    ]

    doc = BaseDocTemplate(str(OUT_PDF), pagesize=letter, leftMargin=LM, rightMargin=RM, topMargin=TM, bottomMargin=BM, title=TITLE, author=f"{FIRM} {FIRM_SUB} (fictional)")
    frame_c = Frame(LM, BM + 0.45 * inch, CW, H - TM - BM - 0.45 * inch, id="c", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    frame_b = Frame(LM, BM, CW, H - TM - BM, id="b", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="cover", frames=[frame_c], onPage=on_cover), PageTemplate(id="body", frames=[frame_b], onPage=on_page)])
    doc.build(story)
    print(f"\nReport written to {OUT_PDF}")


if __name__ == "__main__":
    main()
