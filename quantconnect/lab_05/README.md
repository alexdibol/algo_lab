# Lab 05: Commodity regime detector (CIRD)

Version V2.0 | One file, `main.py` (17.8 KB) | Source notebook: `Commodity_Futures_Regime_Detection_Claude.ipynb`

## Strategy

A Bayesian filter estimates whether each commodity is in an up, flat or down regime. The slope of the futures curve is the prior. The probability gap sets the position, scaled to equal risk per market.

## Method

| Layer | What this file does |
|---|---|
| Financial | Regime-following positions in 17 commodity futures with equal risk per market. |
| Statistical | Bayesian filter over up, flat and down regimes with Student-t evidence; the futures curve is the prior. |
| Machine learning | None. The eight detectors carry weights that the notebook froze on 1991-2009 data. |
| Agentic | None. |

## Data and libraries

- **Data:** CME, CBOT, NYMEX and COMEX futures, hourly and daily, from May 2009. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- 17 of the 22 markets. Gasoil, coffee, cocoa, sugar and cotton trade on ICE, which I could not confirm as free.
- The eight leading detectors that the notebook froze on 1991-2009 data are used with their weights; four minor ones were not printed in the notebook and are left out.
- Curve slopes use typical contract spacing and are refreshed weekly.
- No-trade band 20% instead of 10%, to save orders.
- $10 million account, because contracts are full size. `portfolio_scale` 2 doubles the notebook's average exposure.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2013-01-02 to 2025-12-31 |
| Capital | $10,000,000 |
| Trading | daily at 11:00, 20% no-trade band |
| Training | filter updated daily, nothing refitted |
| Window | recursive, constant memory |
| Orders | 6,456 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | Medium |

Project parameters (optional):

- `signal`: cird | carry | long_only
- `market_vol`: 0.10
- `portfolio_scale`: 2.0

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 05`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 3,391 sessions, 6,456 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- ICE markets are missing. Contracts are full size, so the account is $10 million.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
