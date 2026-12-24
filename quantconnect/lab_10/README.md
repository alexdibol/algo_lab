# Lab 10: Credit style blend

Version V2.0 | One file, `main.py` (19.4 KB) | Source notebook: `Credit_Trading_CDS_ML_Agentic_Claude.ipynb`

## Strategy

Five credit styles (carry, value, momentum, equity lead, compression) on high-yield credit with interest-rate risk hedged away, combined at a 5% risk target.

## Method

| Layer | What this file does |
|---|---|
| Financial | Five credit styles on high yield hedged with Treasuries, combined at a 5% risk target. |
| Statistical | Rolling z-scores, trends and betas. |
| Machine learning | None. The notebook's machine-learning layer is not included. |
| Agentic | None. |

## Data and libraries

- **Data:** Daily bars of HYG, LQD, IEI, IEF, SPY; VIX index. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- CDX indices are not available, so the notebook's own ETF proxy is traded: long HYG, short 0.80 IEI.
- Moody's Baa spread (FRED) is replaced by the gap between fund distribution yields. It reacts more slowly than a quoted spread.
- VIX3M is estimated from the VIX, which affects only the stress exit.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2010-01-04 to 2025-12-31 |
| Capital | $1,000,000 |
| Trading | daily decision, 25% no-trade band |
| Training | none (rolling statistics) |
| Window | rolling 3,300 days |
| Orders | 7,064 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | Medium |

Project parameters (optional):

- `strategy`: blend | premium | stress_exit | carry | value | momentum | equity_lead | compression

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 10`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 4,173 sessions, 7,064 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- HYG is a proxy for CDX. Fund returns also contain liquidity and fee effects.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
