# Lab 12: Long-short equity factors

Version V2.0 | One file, `main.py` (20.7 KB) | Source notebook: `Lab_12_Long_Short_Equity.ipynb`

## Strategy

Each month, combine value, momentum, quality, investment and size into one score. Go long the best and short the worst S&P 500 companies, neutral to beta, size and sector.

## Method

| Layer | What this file does |
|---|---|
| Financial | Dollar-neutral long-short portfolio of S&P 500 members, neutral to beta, size and sector. |
| Statistical | Rank composites and least-squares projection. |
| Machine learning | None. The notebook's machine-learning scores are not included. |
| Agentic | None. |

## Data and libraries

- **Data:** SPY constituents, Morningstar fundamentals, daily equity bars. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- Fama-French factor data is not in QuantConnect, so size exposure uses market value and residuals use a market model.
- About 30 names enter per side instead of the whole index, to save orders.
- Moves half-way to the new book each month, one of the speeds tested in the notebook.
- The machine-learning scores are not included.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2015-01-02 to 2025-12-31 |
| Capital | $2,000,000 |
| Trading | monthly, half-way to the new book |
| Training | none (ranks and projections) |
| Window | rolling 5 years |
| Orders | 6,521 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | Medium |

Project parameters (optional):

- `score`: five_style | price | momentum | value | quality | investment | size | defensive | reversal
- `names_per_side`: 30
- `speed`: 0.5
- `leg_exposure`: 0.90

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 12`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 2,869 sessions, 6,521 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- No borrowing cost is modelled. Free access to Morningstar data must be confirmed on your account.
- Neutrality is exact for each new book; blending with last month's book leaves small residual exposures.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
