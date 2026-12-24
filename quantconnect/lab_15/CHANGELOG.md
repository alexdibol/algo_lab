# Lab 15: change report

**V2.0, 24 December 2026.** Compared with V1 (several files).

| Area | Change |
|---|---|
| 1. Software architecture | All modules are merged into one `main.py`. `QCAlgorithm` is imported explicitly, the algorithm class comes first, and scientific libraries and the constants that need them load inside `initialize()`. |
| 2. Computational efficiency | The policy rate is looked up once per day and stored history is trimmed. |
| 3. Data sources | None. |
| 4. Financial methodology | The smallest trade rises from 0.50% to 0.75% of equity, to save orders. With the old value, all orders matched V1. |
| 5. Risk management | At the order limit the whole book is closed. |
| 6. Execution | Stale orders are cancelled. |
| 7. Diagnostics | Version, dates, capital, library versions, first-session check, yearly heartbeat, event counts, rejected orders and a final status. Logs stay under 9 KB, because free accounts keep 10 KB per backtest. |

## Cause of the error that started this revision

`No module named 'config'` means that `main.py` was running without its companion files. V1 needed all of them in the project; this version needs none.
