# Lab 11: Merger arbitrage

Version V2.0 | One file, `main.py` (29.1 KB) | Source notebook: `Lab_11_Merger_Arbitrage.ipynb`

## Strategy

Buy targets after the announcement when the spread pays at least 4% a year over cash and is not above 12%. In stock deals, short the acquirer in the agreed ratio. 2% of capital per deal.

## Method

| Layer | What this file does |
|---|---|
| Financial | Buy announced targets when the annualised spread is attractive; hedge stock deals with the acquirer. |
| Statistical | Hazard rates blended with a prior, as an optional rule. |
| Machine learning | None. The notebook's random forest is not included. |
| Agentic | None. The notebook's Claude review is not included. |

## Data and libraries

- **Data:** The notebook's table of 247 deals (inside `main.py`) and daily bars, including companies that were later delisted. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- Deal terms are typed into the file because QuantConnect has no deal feed. The strategy therefore runs only from March 2015 to March 2017.
- Tickers are resolved as of the announcement date.
- Outcomes are read only after their public date.
- Idle cash earns nothing. The random-forest and Claude reviews are not included; the notebook found the market price beat every model.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2015-03-23 to 2017-03-31 |
| Capital | $1,000,000 |
| Trading | deals checked daily, new positions every 5 sessions |
| Training | hazard estimates updated weekly (optional rule) |
| Window | all resolved deals |
| Orders | 559 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | Low |

Project parameters (optional):

- `rule`: spread_rule | every_deal | cash_deals | stock_deals | hazard
- `weight`: 0.02

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 11`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 530 sessions, 559 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- The deal table covers March 2015 to March 2017 only. Target names, category flags and closing guidance were not used by the code and were removed to fit one file.
- To extend it, add rows to `DEALS_RAW` in `main.py`.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
