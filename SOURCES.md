# Real US market data used by the model

File: `us_market_daily_long.csv` (daily, business days; blank = no observation that day).
Snapshot assembled 30 Nov 2026 from public mirrors of the official series, then validated:
every series matched an independent second copy exactly on all overlapping dates, and spot
values matched figures checked against primary sources (FRED, Treasury, Nasdaq, S&P, Cboe).

| Column | Series | Original source | Coverage in file |
| --- | --- | --- | --- |
| NASDAQCOM | Nasdaq Composite, close | Nasdaq OMX via FRED (NASDAQCOM) | 1990 to 27 Nov 2026 |
| SP500 | S&P 500, close | S&P Dow Jones Indices via FRED (SP500; FRED keeps 10 years) | 28 Nov 2016 to 27 Nov 2026 |
| DGS10 | 10-year Treasury constant maturity, % | Federal Reserve H.15 via FRED (DGS10) | 1990 to 25 Nov 2026 |
| DTWEXBGS | Nominal broad US dollar index | Federal Reserve H.10 via FRED | 2 Jan 2006 to 20 Nov 2026 |
| WTI_SPOT | WTI Cushing spot, $/bbl | US EIA (via datasets/oil-prices) | 1990 to 24 Nov 2026 |
| VIX | Cboe VIX, close | Cboe (via datasets/finance-vix) | 1990 to 27 Nov 2026 |

File: `us_treasury_curve_daily.csv` - Treasury constant-maturity yields (%), Federal Reserve H.15 via FRED:
DGS1MO, DGS3MO, DGS6MO, DGS1, DGS2, DGS3, DGS5, DGS7, DGS10, DGS20, DGS30; 1990 to 25 Nov 2026
(1-month from 2001; 30-year not published Feb 2002 - Feb 2006). Recent full-curve copy (2014 to 25 Nov 2026)
joined to long-history copies; all four independent copies agree exactly on every overlapping day, the
10-year matches DGS10 above on all 9,231 days, and spot values match published figures (e.g. 6 Nov 2026:
2-year 4.51%, 10-year 4.86%).

## ICE BofA credit spreads (not in this folder)

The model also uses two licensed series, ICE BofA US Corporate OAS (BAMLC0A0CM) and ICE BofA US High
Yield OAS (BAMLH0A0HYM2). They are NOT included in this repository. The model reads them from
`data/private/ice_bofa_oas.csv` (columns: date, BAMLC0A0CM, BAMLH0A0HYM2, in percent), which is
git-ignored. Without that file the model runs on synthetic market history instead.

- Licence: ICE Data Indices, LLC licenses these series to FRED. FRED's series notes say reproduction
  requires ICE's prior written permission, so keep the file out of any public repository and do not
  publish charts or tables of the values. The public report uses them only to calibrate the model.
- History: FRED now serves only the last three years of these series. The copy used here joins an
  archived earlier FRED download (31 Dec 1996 to 2 Jun 2026, found in a public GitHub repository) to a
  recent FRED download (Nov 2023 to 26 Nov 2026); the two agree exactly on all 659 overlapping days.
  Longer history otherwise needs a licence from ICE.
- Holidays: ICE publishes a value on US market holidays that repeats the previous day (e.g. 26 Nov
  2026, Thanksgiving), so the last real print in the file is 25 Nov 2026.
