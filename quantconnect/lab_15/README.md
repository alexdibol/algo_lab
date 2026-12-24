# Lab 15: Autonomous portfolio

Version V2.0 | One file, `main.py` (29.4 KB) | Source notebook: `Lab_15_Autonomous_Quantitative_Portfolio.ipynb`

## Strategy

Run twelve strategies as virtual books, allocate capital by equal risk contribution at a 5% volatility target, and pass every allocation through a risk gate: risk share, volatility, gross exposure, beta and drawdown.

## Method

| Layer | What this file does |
|---|---|
| Financial | Twelve course strategies run as virtual books; capital follows equal risk contribution at 5% volatility. |
| Statistical | Ledoit-Wolf covariance over 504 days, a faster estimate as a second opinion, and coordinate descent. |
| Machine learning | None. The notebook's forecasts are not included. |
| Agentic | The notebook's committee is replaced by a risk gate of fixed limits: risk share, volatility, gross exposure, beta and drawdown. |

## Data and libraries

- **Data:** Daily bars of 23 ETFs and the 100 largest S&P 500 members; SPY constituents; VIX index. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas, scikit-learn. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- Nine strategies are rebuilt on ETFs. Merger arbitrage (MNA), the volatility premium (short VIXY), structured products (PBP) and fundamentals (IWD, IWF, QUAL) are fund proxies.
- Pairs, news and factor strategies use the 100 largest members. They receive capital after one year of virtual returns.
- The default window is 2017 to 2025, because the orders of twelve strategies fill the order limit in about nine years.
- Orders go out every tenth session and at each month start, to save orders; the virtual books update daily.
- The equal-risk rule and the 12-month tilt are included; ML forecasts and the Claude committee are not.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2017-01-03 to 2025-12-31 |
| Capital | $5,000,000 |
| Trading | every 10 sessions and at month start |
| Training | covariance and allocation monthly |
| Window | rolling 504 days (covariance), 1,000 (signals) |
| Orders | 6,606 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | High |

Project parameters (optional):

- `allocation`: erc | trend_tilt | equal
- `trade_every`: 10 (1 = daily; shorten the dates)

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 15`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 2,347 sessions, 6,606 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- Several strategies are fund proxies, so this is a study of allocation, not of the original strategies.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
