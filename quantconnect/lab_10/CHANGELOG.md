# Lab 10: change report

**V2.0, 24 December 2026.** Compared with V1 (several files).

| Area | Change |
|---|---|
| 1. Software architecture | All modules are merged into one `main.py`. `QCAlgorithm` is imported explicitly, the algorithm class comes first, and scientific libraries and the constants that need them load inside `initialize()`. |
| 2. Computational efficiency | Stored history is limited to 3,300 days, the policy rate is looked up once per day, and the no-trade loop is faster. |
| 3. Data sources | None. |
| 4. Financial methodology | None intended. With unlimited history, all orders matched V1; with 3,300 days, small differences are possible because no-trade bands depend on the starting point. |
| 5. Risk management | At the order limit the whole book is closed. |
| 6. Execution | Stale orders are cancelled. |
| 7. Diagnostics | Version, dates, capital, library versions, first-session check, yearly heartbeat, event counts, rejected orders and a final status. Logs stay under 9 KB, because free accounts keep 10 KB per backtest. |

## Cause of the error that started this revision

`No module named 'config'` means that `main.py` was running without its companion files. V1 needed all of them in the project; this version needs none.
