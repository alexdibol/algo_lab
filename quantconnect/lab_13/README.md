# Lab 13: Volatility risk premium

Version V2.0 | One file, `main.py` (21.5 KB) | Source notebook: `Lab_13_Volatility_Trading.ipynb`

## Strategy

Each month, compare the implied volatility of at-the-money SPY options with a HAR + VIX forecast. Sell the straddle when options look dear, buy it when cheap, and hedge the delta daily.

## Method

| Layer | What this file does |
|---|---|
| Financial | Sell or buy the monthly at-the-money SPY straddle and hedge its delta daily. |
| Statistical | HAR regression on range-based variance and VIX. |
| Machine learning | Gradient boosting as an alternative forecast. |
| Agentic | None. |

## Data and libraries

- **Data:** SPY shares and SPY options at minute resolution; VIX index. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas, scikit-learn, SciPy. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- Real QuantConnect quotes replace the notebook's public option archive; history starts in 2012 instead of 2008.
- Realised variance uses daily ranges plus overnight gaps.
- GJR-GARCH is not included; HAR + VIX, boosting and their average are.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2012-06-01 to 2025-12-31 |
| Capital | $1,000,000 |
| Trading | monthly straddle, daily delta hedge |
| Training | monthly (HAR regression + boosting) |
| Window | rolling 15 years |
| Orders | 3,585 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | Medium |

Project parameters (optional):

- `mode`: rule | short | short_wings | long | scaled
- `forecast`: har_vix | boosting | average
- `band`: 0.05
- `notional`: 1.0

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 13`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 3,544 sessions, 3,585 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- A short straddle can lose heavily in one day. `mode` = `short_wings` limits that loss.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
