# Lab 01: change report

**V4.1, 24 December 2026.** Compared with V4.

| Area | Change |
|---|---|
| 1. Software architecture | The V4 structure is kept. V4.1 adds a guard for LEAN versions that replace Python’s `Exception`, and shortens the shared code to fit 32 KB. |
| 2. Computational efficiency | None beyond V4 (10-session rebalance, 3- and 6-month refits, 8-year window). |
| 3. Data sources | None. |
| 4. Financial methodology | None. In the simulator, V4.1 placed exactly the same orders as the V4 file. |
| 5. Risk management | None. |
| 6. Execution | Orders that find no opening price are cancelled the next time an order is sent. |
| 7. Diagnostics | Version, dates, capital, library versions, first-session check, yearly heartbeat, event counts, rejected orders and a final status. Logs stay under 9 KB, because free accounts keep 10 KB per backtest. |

## Earlier versions

`previous/main_v4.py` is the working V4 file, unchanged.
