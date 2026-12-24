# Lab 03: Fibonacci retracements

Version V2.0 | One file, `main.py` (20.1 KB) | Source notebook: `Fibonacci_Retracements_Study.ipynb`

## Strategy

Limit orders at the 38.2%, 50% and 61.8% retracements of swings that are confirmed without hindsight, in both directions. Target and stop are 1 ATR away; positions close after 20 sessions.

## Method

| Layer | What this file does |
|---|---|
| Financial | Limit orders at retracement levels of confirmed swings, with target and stop one ATR away and a 20-session time exit. Two placebo level sets test the idea. |
| Statistical | Causal zigzag swing detection with Wilder ATR. |
| Machine learning | None. The notebook's filter studied touches and did not trade. |
| Agentic | None. |

## Data and libraries

- **Data:** Hourly and daily bars of 12 US-listed ETFs. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- 45 Yahoo instruments become 12 ETFs, one or more per market family; foreign indices, futures, FX and crypto are represented by US-listed funds (FXE, GLD, USO, EWJ, EWW).
- Stops are checked on hourly bars, so a fast move can fill beyond 1 ATR.
- The machine-learning filter is left out: the notebook used it to study touches, not to trade.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2012-01-03 to 2025-12-31 |
| Capital | $1,000,000 |
| Trading | orders refreshed daily, stops watched hourly |
| Training | none |
| Window | 14-day ATR, swings up to 250 days |
| Orders | 5,982 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | Medium |

Project parameters (optional):

- `level_set`: fib | placebo_low | placebo_high (run all three: a real effect must beat both placebos)
- `swing_atr`: 3.0
- `risk_per_trade`: 0.0025

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 03`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 3,652 sessions, 5,982 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- Stops are checked on hourly bars, so losses can exceed one ATR.
- The notebook's own design expects little or no Fibonacci edge.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
