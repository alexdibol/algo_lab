# Lab 09: Structured index payoffs

Version V2.0 | One file, `main.py` (22.7 KB) | Source notebook: `Structured_Products_Index_Options.ipynb`

## Strategy

At each monthly expiry, forecast volatility, value five structures against real option prices, and hold the one with the highest certainty equivalent: index, covered call, cash-secured put, collar or put-spread collar.

## Method

| Layer | What this file does |
|---|---|
| Financial | Each month hold the index, a covered call, a cash-secured put, a collar or a put-spread collar, whichever has the highest certainty equivalent. |
| Statistical | Certainty equivalents over the standardised shocks of past months. |
| Machine learning | Ridge plus gradient boosting forecast 21-day volatility, refitted yearly. |
| Agentic | None. |

## Data and libraries

- **Data:** SPY shares and SPY options at minute resolution; VIX index. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas, scikit-learn, SciPy. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- Real option quotes replace the notebook's modelled option surface.
- American SPY options replace European index options; a daily check restores the shares after early assignment.
- SPY shares replace index futures.
- The one-year notes (autocallable, buffered and others) are not traded: they are issuer products with no listed market.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2012-06-01 to 2025-12-31 |
| Capital | $1,000,000 |
| Trading | monthly at option expiry |
| Training | once a year (Ridge + boosting) |
| Window | rolling 15 years |
| Orders | 357 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | Low |

Project parameters (optional):

- `structure`: auto | index | call | put | collar | putspread
- `forecast`: ml | vix

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 09`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 3,544 sessions, 357 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- Fills use quoted SPY option prices; early assignment is repaired once a day.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
