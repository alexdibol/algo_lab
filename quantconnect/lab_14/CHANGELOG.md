# Lab 14: change report

**V2.0, 24 December 2026.** Compared with V1 (several files).

| Area | Change |
|---|---|
| 1. Software architecture | All modules are merged into one `main.py`. `QCAlgorithm` is imported explicitly, the algorithm class comes first, and scientific libraries and the constants that need them load inside `initialize()`. |
| 2. Computational efficiency | The test ends on 28 March 2024 instead of 28 June 2024, to stay well below the order limit. |
| 3. Data sources | None. |
| 4. Financial methodology | None. All orders matched V1 over the days compared. |
| 5. Risk management | No parent order starts after the order limit. |
| 6. Execution | None. |
| 7. Diagnostics | Version, dates, capital, library versions, first-session check, yearly heartbeat, event counts, rejected orders and a final status. Logs stay under 9 KB, because free accounts keep 10 KB per backtest. |

## Cause of the error that started this revision

`No module named 'config'` means that `main.py` was running without its companion files. V1 needed all of them in the project; this version needs none.
