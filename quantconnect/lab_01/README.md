# Lab 01: AEGIS index allocation

Version V4.1 | One file, `main.py` (31.4 KB) | Source notebook: `AEGIS_Agentic_Index_Strategy.ipynb`

## Strategy

Long-only allocation across ten index ETFs. A hidden Markov model reads the market regime, LightGBM plus Ridge rank the assets, a committee sets tilts, Black-Litterman blends the views, and a convex program picks weights under a 10% volatility budget.

## Method

| Layer | What this file does |
|---|---|
| Financial | Black-Litterman portfolio of ten index ETFs under a 10% volatility budget, a stress-dependent equity cap and a drawdown brake. |
| Statistical | Three-state Gaussian hidden Markov model (forward filter only); half Ledoit-Wolf, half exponentially weighted covariance; convex optimisation. |
| Machine learning | Three LightGBM models and a Ridge anchor, trained walk-forward with purging and an embargo; trust depends on realised rank correlation. |
| Agentic | The notebook's Claude committee is a set of fixed rules: macro strategist, quant researcher, risk officer with a veto, chief investment officer. |

## Data and libraries

- **Data:** Daily bars of SPY, QQQ, IWM, DIA, EFA, EEM, TLT, IEF, GLD, BIL, HYG, LQD; VIX index; LEAN's built-in policy rate. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas, SciPy, hmmlearn, LightGBM, scikit-learn, CVXPY. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- VIX3M is replaced by an estimate: a point between today's VIX and its one-year median (`features.synthetic_term`).
- Treasury yield indices are replaced by yield moves inferred from IEF.
- The Claude committee is replaced by the notebook's own rule-based committee.
- Rebalancing every 10 sessions instead of daily, to save orders and computing time. Orders fill at the next open, not the next close.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2011-01-03 to 2025-12-31 |
| Capital | $1,000,000 |
| Trading | every 10 sessions |
| Training | LightGBM + Ridge every 3 months, HMM every 6 |
| Window | rolling 8 years |
| Orders | 655 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | High |

Project parameters (optional):

- `rebalance_days`: 10

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 01`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud (V4 was) |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally; the V4 run confirms them in the cloud |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 3,913 sessions, 655 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- The V4 file is 34.4 KB, above the free plan's 32 KB limit per file; V4.1 is shorter.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
