# Integrated Market and Credit Risk Stress Test

A Python model of an integrated stress test for a US bank, with a board-level PDF report and a Jupyter notebook.

Scenario: **"AI Unwind meets the Bond Vigilantes"**, a one-quarter shock starting 27 November 2026. Tech equities fall
35%, broad equities 18%, the 10-year Treasury yield rises 110bp, IG spreads widen 120bp, HY spreads 450bp, the dollar
falls 6%, oil falls 20% and VIX rises 22 points. The Fed hikes again and Treasuries fall with stocks instead of
hedging them.

Prepared by Hardik Trehan (independent project).

> **Data.** Market data are real US data (daily, to 27 Nov 2026) in `data/market/`, with sources and checks in
> `data/market/SOURCES.md`. The bank, its portfolios and its counterparties are synthetic. Only the forward scenario
> quarter is simulated. Nothing here is a forecast or investment advice.
>
> **ICE BofA credit spreads are not included.** They are licensed data. The model reads them from
> `data/private/ice_bofa_oas.csv`, which is git-ignored; see `data/market/SOURCES.md` for the format and terms.
> Without that file the model runs on synthetic market history. Printed tables, charts and the report never show
> ICE values (`PUBLIC_OUTPUTS = True` in the model).

## Files

| File | What it is |
| --- | --- |
| `integrated_stress_model.py` | The model: market, credit, counterparty, liquidity and capital, run end to end |
| `rates_engine.py` | Interest-rate risk: Treasury curve fitting, PCA, Diebold-Li simulation, EVE, NII, rate shocks |
| `build_report.py` | Runs the model and builds the PDF report |
| `integrated_stress_test.ipynb` | Notebook: the model step by step, then every report chart one at a time, with short readings |
| `data/market/us_market_daily_long.csv` | Daily Nasdaq, S&P 500, 10y Treasury, dollar index, WTI, VIX |
| `data/market/us_treasury_curve_daily.csv` | Daily Treasury yields at 11 maturities, 1 month to 30 years |
| `data/market/SOURCES.md` | Where each series comes from and how it was checked |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python integrated_stress_model.py          # full run, about 30 seconds
python integrated_stress_model.py --fast   # fewer simulations, about 15 seconds
python build_report.py                     # model run plus the PDF report
```

To use the notebook, `pip install notebook` and open `integrated_stress_test.ipynb` from the repository folder.
Keep `rates_engine.py`, `build_report.py` and `data/` next to it.

Runs are reproducible: the random seed is fixed (`SEED` near the top of the model).

## Outputs

Everything is written to `stress_output/` (ignored by git; re-create any time).

| File | Contents |
| --- | --- |
| `Integrated_Stress_Test_Report.pdf` | The board report (from `build_report.py`) |
| `report.txt` | Full text output of the model, section by section |
| `stress_report.pdf` | Text output plus the model's own charts |
| `summary.json` | Headline numbers |
| `backtest_summary.csv`, `var_backtest_series.csv` | VaR and ES backtests and the daily series |
| `counterparty_metrics.csv` | EE, PFE, EPE, CVA by counterparty, base and stressed |
| `loan_book.csv`, `pd_backtest.csv` | The synthetic loan book and the PD calibration tests |
| `market_levels.csv` | Market levels used: real history plus the scenario quarter (includes ICE spreads: keep private) |
| `*.png` | The model's charts |

## The report

17 pages:

- **Main report (pages 1 to 11).** Bottom line, starting point, scenario design against US history, relationships that
  break in stress, interest-rate risk, where the losses come from, transaction costs, the loopholes and a nine-quarter
  capital path, model performance on real data, and recommended actions.
- **Appendix A.** Data, methodology and key assumptions.
- **Appendix B.** Counterparty credit risk (exposure profiles, CVA, wrong-way risk, Merton), loan-book loss
  distributions, the market-risk tail and VaR breakdown, and the reverse stress test.
- **Appendix C.** Residual risk: what is left after hedges and actions, and how far key numbers move across reasonable
  models.
- **Disclosure appendix.**

## What the model covers

| Area | Methods |
| --- | --- |
| Market data | Real daily US data; historical stress episodes; rolling equity-yield and equity-dollar correlations; stress regime defined as VIX at or above 28 |
| Trading book | Linear sensitivities plus Black-Scholes full revaluation of the sold index puts |
| Market risk | Historical and age-weighted simulation, delta-normal with Euler component VaR, Cornish-Fisher, EWMA, GARCH-filtered simulation, EVT (peaks over threshold), t-copula Monte Carlo, stressed VaR |
| Backtesting | Kupiec, Christoffersen independence and conditional coverage, traffic light, Acerbi-Szekely (ES) |
| Transaction costs | Half bid-ask spread plus square-root market impact at 20% of daily volume; stressed spreads, volume and volatility; option buy-back and delta re-hedging; actions taken now vs after the shock |
| Counterparty risk | Monte Carlo exposure with CSA threshold, margin and close-out period; EE, PFE, EPE, EEPE; CVA with wrong-way risk |
| Structural credit | Merton model, distance to default |
| Loan book | CreditMetrics migration and default, Gaussian and t copulas, downturn LGD, stressed drawdowns, Vasicek, Euler ES allocation |
| PD validation | Binomial, Jeffreys and correlation-adjusted tests, Hosmer-Lemeshow, AUROC |
| Market to credit link | Sector credit factors regressed on market factors; scenario credit shocks are fitted values; stressed CDS from Vasicek conditional PDs |
| Integration | One joint simulation of market and credit losses vs assumed copulas; implied correlation and tail dependence |
| Interest-rate risk (`rates_engine.py`) | Nelson-Siegel-Svensson curve on 11 Treasury maturities; PCA and a plausibility test against every quarter since 1990; Diebold-Li Monte Carlo; cash-flow EVE, key-rate durations and the six Basel rate shocks; MBS prepayment; deposit betas that rise with rates, and deposit outflows; NII by quarter |
| The bank | Illustrative $100bn bank: balance sheet, AFS and HTM losses, 30-day liquidity stress, CET1 bridge against an 11% target |
| Management actions | Five actions priced net of transaction costs and tax, taken now vs after the shock |
| Loopholes | Assumptions that fail in stress, each quantified: HTM losses, tail credit losses, B-rated PDs, the stock-bond hedge, deposit betas, acting late, fast deposit runs, clearing margin and downgrade triggers, diversification |
| Residual risk (section 13f) | Scenario rerun with each hedge and action in place on the same random draws; model-risk ranges |
| Capital path | Nine quarters: rate path, behavioural deposits, year-two credit losses, AFS pull to par, dividends and buybacks |
| Reverse stress | Most likely scenario for a target trading loss, solved with full revaluation |

## Changing assumptions

The inputs are named constants near the top of `integrated_stress_model.py`: `SCENARIO`, `BANK` (balance sheet, RWA,
earnings, run-off rates, distributions, capital-path settings), `TradingBook` positions, `COUNTERPARTIES` (trades,
CDS, margin terms), `PD_MODEL` and the rating transition matrix. The banking book for the rate analysis
(securities, loans, deposits, funding, hedges) is set in `default_bank()` in `rates_engine.py`. Edit and re-run.

## Known simplifications

- The trading book is static through the scenario quarter (no rebalancing).
- The one-year market loss used for capital aggregation is scaled from 10-day losses (square root of time).
- The loan-book stress is a one-year expected loss conditional on a one-quarter market shock.
- The counterparty jump-to-default line is a deliberate overlay and partly overlaps CVA.
- Treasury constant-maturity par yields are fitted as par yields for the curve, but the Diebold-Li model treats them
  as zero-coupon yields, a standard shortcut.
- Deposit behaviour (betas, outflows, behavioural life) is a calibrated assumption, not estimated from bank data.
