# Lab 02: change report

**V2.0, 24 December 2026.** Compared with V1 (several files).

| Area | Change |
|---|---|
| 1. Software architecture | All modules are merged into one `main.py`. `QCAlgorithm` is imported explicitly, the algorithm class comes first, and scientific libraries and the constants that need them load inside `initialize()`. |
| 2. Computational efficiency | Training uses a rolling 10-year window instead of all data since 2003; stored history is trimmed to match. |
| 3. Data sources | None. |
| 4. Financial methodology | The training window. With the old window, all orders matched V1. |
| 5. Risk management | If the regime model does not converge, the previous model stays in use and the failure is counted. V1 would have stopped the backtest. |
| 6. Execution | Stale orders are cancelled. |
| 7. Diagnostics | Version, dates, capital, library versions, first-session check, yearly heartbeat, event counts, rejected orders and a final status. Logs stay under 9 KB, because free accounts keep 10 KB per backtest. |

## Cause of the error that started this revision

`No module named 'config'` means that `main.py` was running without its companion files. V1 needed all of them in the project; this version needs none.
