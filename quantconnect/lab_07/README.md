# Lab 07: News-event drift

Version V2.0 | One file, `main.py` (21.8 KB) | Source notebook: `News_Trading_ML_Agentic_Claude.ipynb`

## Strategy

After a large abnormal move, wait one session, forecast the 20-day drift with gradient boosting, and hold the strongest signals with a market hedge.

## Method

| Layer | What this file does |
|---|---|
| Financial | Follow the 20-day drift after large abnormal moves, hedged with SPY. |
| Statistical | Abnormal returns against liquid stocks; volatility-scaled shocks; empirical-Bayes cells as an option. |
| Machine learning | Histogram gradient boosting on eight market features, refitted quarterly. |
| Agentic | None. The notebook's language-model reading of headlines is not included. |

## Data and libraries

- **Data:** The 500 most traded US stocks (monthly selection), daily bars, Morningstar filing dates, SPY. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas, scikit-learn. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- The largest departure in the collection: the file reads no news. An event is a move above 3% and 2.5 standard deviations.
- The headline's reason is replaced by a proxy: a recent company report, heavy volume, or neither. It only matters with `use_cells` = 1.
- The text model is dropped. The model the notebook froze (boosting on market features, 20 days) needs no text and is kept.
- At most three new positions a day, to save orders.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2016-01-04 to 2021-12-31 |
| Capital | $1,000,000 |
| Trading | daily, at most 3 new positions |
| Training | quarterly |
| Window | last 12,000 finished events |
| Orders | 2,891 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | High |

Project parameters (optional):

- `hold_days`: 20
- `min_shock`: 2.5
- `use_cells`: 0
- `max_new_per_day`: 3
- `n_stocks`: 500

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 07`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 1,565 sessions, 2,891 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- **It reads no news.** It tests drift after price shocks, which is a different question from the notebook's.
- The Tiingo news feed was a paid add-on in the past and its status on the free plan is unclear, so it is not used. The first months only collect events; trading starts after 800 have finished.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
