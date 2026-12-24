# Lab 06: Fundamental quality and value

Version V2.0 | One file, `main.py` (16.7 KB) | Source notebook: `fundamentals_sp500_haiku.ipynb`

## Strategy

Score 200 S&P 500 companies each quarter on quality, value, improvement and discipline, against their own sector. Hold the best 40 in equal weights and keep a name until it falls below 60th.

## Method

| Layer | What this file does |
|---|---|
| Financial | Quarterly portfolio of the 40 best companies on quality, value, improvement and discipline, ranked inside their sector. |
| Statistical | Percentile ranks and equal weights; nothing is fitted. |
| Machine learning | None. |
| Agentic | None. The notebook's Claude Haiku reading of companies is not included. |

## Data and libraries

- **Data:** SPY constituents, Morningstar fundamentals, daily equity bars. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- Morningstar statements replace SEC filings.
- Analyst ratings have no free source, so the *Fundamentals* score is used rather than *Fundamentals + analysts*.
- The lottery draws different companies than the notebook because identifiers differ.
- 2014 only collects year-ago statements; trading starts in 2015.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2014-01-02 to 2025-12-31 |
| Capital | $1,000,000 |
| Trading | quarterly |
| Training | none (equal weights, nothing fitted) |
| Window | 5 quarterly snapshots |
| Orders | 1,860 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | Low |

Project parameters (optional):

- `strategy`: fundamentals | strongest | quality | value | improvement | discipline
- `n_universe`: 200
- `n_hold`: 40
- `sell_rank`: 60

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 06`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 3,130 sessions, 1,860 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- The first year only collects year-ago statements. Free access to Morningstar data must be confirmed on your account.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
