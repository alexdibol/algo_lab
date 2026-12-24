# Lab 14: Optimal execution

Version V2.0 | One file, `main.py` (17.5 KB) | Source notebook: `Lab_14_Market_Microstructure_and_Execution.ipynb`

## Strategy

Trade a large AAPL order between 11:00 and 13:00 with an Almgren-Chriss schedule, and score TWAP, VWAP, adaptive VWAP and POV on the same prices. The result is implementation shortfall in basis points.

## Method

| Layer | What this file does |
|---|---|
| Financial | Execute a parent order between 11:00 and 13:00 and measure implementation shortfall. |
| Statistical | Almgren-Chriss schedule; price impact estimated from minute flow (Kyle's lambda). |
| Machine learning | None. The notebook's machine-learning tilts are not included. |
| Agentic | None. |

## Data and libraries

- **Data:** AAPL minute trades and minute bid/ask quotes. No API key, download or paid feed.
- **Libraries:** NumPy. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- Order-book depth (LOBSTER) is not available, so impact is estimated from minute flow and price changes.
- Five-minute child orders instead of one-minute, to save orders.
- It buys one day and sells the next, so the account's profit mostly reflects holding AAPL overnight. Judge it by the shortfall statistics, not by the return.
- Passive limit orders, machine-learning tilts and the stress simulator are not included.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2023-01-03 to 2024-03-28 |
| Capital | $400,000,000 |
| Trading | 24 five-minute child orders a day |
| Training | impact and volume profile recalibrated daily |
| Window | rolling 20 days |
| Orders | 7,512 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | Low |

Project parameters (optional):

- `policy`: ac | twap | vwap | vwap_adaptive | pov
- `ticker`: AAPL
- `participation`: 0.10
- `urgency`: 1.5

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 14`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 323 sessions, 7,512 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- The account's profit mostly reflects holding AAPL overnight. Judge the shortfall lines in the log.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
