# Lab 08: Yield-curve trading

Version V2.0 | One file, `main.py` (18.4 KB) | Source notebook: `Yield_Curve_Trading.ipynb`

## Strategy

Trade the 2s10s and 5s30s slopes and a factor-neutral 2s5s10s butterfly, sized by DV01. The signal is the average of carry, momentum, value and policy cycle.

## Method

| Layer | What this file does |
|---|---|
| Financial | Steepeners and a factor-neutral butterfly in Treasury futures, sized by DV01 at a 10% volatility target. |
| Statistical | PCA of yield changes for the butterfly weights; carry, momentum, value and policy signals. |
| Machine learning | None. The notebook's ridge and boosting layers are not included. |
| Agentic | None. |

## Data and libraries

- **Data:** ZT, ZF, ZN and ZB futures; LEAN's built-in policy rate. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- FRED yields are replaced by yields implied by futures prices, using an approximate maturity for each contract.
- The three-month bill is the Fed's primary credit rate less a fixed gap.
- The ridge, boosting and Claude layers are not included; this is the notebook's mainstream combination.
- $10 million account.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2012-07-02 to 2025-12-31 |
| Capital | $10,000,000 |
| Trading | daily decision at 11:00, 25% trade band |
| Training | butterfly weights monthly (PCA) |
| Window | rolling 1,000 days |
| Orders | 1,849 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | Medium |

Project parameters (optional):

- `signal`: combo | carry | momentum | value | policy

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 08`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 3,523 sessions, 1,849 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- Yields are approximations from futures prices, so levels differ from published yields.
- Nothing trades until about three years of futures history exist, from mid-2012.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
