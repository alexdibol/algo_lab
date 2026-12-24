# Lab 04: S&P 500 pairs trading

Version V2.0 | One file, `main.py` (19.4 KB) | Source notebook: `SP500_Pairs_Trading_Benchmark.ipynb`

## Strategy

Every six months, test all same-sector pairs in a random draw of 200 index members over the past year. Trade the 20 most cointegrated: open at 2 standard deviations, close at the mean, stop at 4.

## Method

| Layer | What this file does |
|---|---|
| Financial | Market-neutral pairs inside S&P 500 sectors: open at 2 standard deviations, close at the mean, stop at 4. |
| Statistical | Engle-Granger cointegration test and half-life; distance and correlation as options. |
| Machine learning | None. The notebook's Kalman, clustering and PCA variants are not included. |
| Agentic | None. |

## Data and libraries

- **Data:** SPY constituents, Morningstar sector codes, daily equity bars. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas, statsmodels. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- Membership is point-in-time, which removes the survivorship bias the notebook warns about.
- Morningstar sectors replace GICS sectors.
- Kalman, clustering, PCA and Claude variants are not included; the notebook's baseline and two alternatives are.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2011-01-03 to 2025-12-31 |
| Capital | $1,000,000 |
| Trading | daily check, trades only when a pair opens or closes |
| Training | new pairs every 126 sessions |
| Window | 252-day formation window |
| Orders | 4,168 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | Medium |

Project parameters (optional):

- `method`: coint | distance | correlation
- `n_stocks`: 200
- `n_pairs`: 20
- `gross`: 1.0

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 04`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 3,913 sessions, 4,168 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- No borrowing cost or short availability is modelled.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
