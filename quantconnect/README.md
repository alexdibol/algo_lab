# Algo Trading Labs: QuantConnect implementations

One folder per laboratory. Each `main.py` is complete: create a Python project in QuantConnect, delete the default code, paste the file, and press **Backtest**. No other file is needed.

| Lab | Strategy | Main change from the notebook |
|---|---|---|
| [01](lab_01/) | AEGIS index allocation | VIX3M and yields estimated; committee is rules |
| [02](lab_02/) | Regime-aware, meta-labeled trend | Claude overlay omitted |
| [03](lab_03/) | Fibonacci retracements | 12 ETFs for 45 instruments |
| [04](lab_04/) | S&P 500 pairs trading | Morningstar sectors; ML variants omitted |
| [05](lab_05/) | Commodity regime detector (CIRD) | 17 of 22 markets |
| [06](lab_06/) | Fundamental quality and value | Morningstar for SEC filings; no analyst ratings |
| [07](lab_07/) | News-event drift | No news read; price shocks instead |
| [08](lab_08/) | Yield-curve trading | Yields implied from futures |
| [09](lab_09/) | Structured index payoffs | SPY options for index options; issuer notes omitted |
| [10](lab_10/) | Credit style blend | HYG and IEI for CDX |
| [11](lab_11/) | Merger arbitrage | Deal table inside the file; 2015-2017 only |
| [12](lab_12/) | Long-short equity factors | No Fama-French data; 30 names per side |
| [13](lab_13/) | Volatility risk premium | GJR-GARCH omitted |
| [14](lab_14/) | Optimal execution | Impact from minute bars, no order book |
| [15](lab_15/) | Autonomous portfolio | Several strategies are fund proxies |

Each folder also has a `README.md` (method, settings, limits, validation) and a `CHANGELOG.md`. [COLLECTION_AUDIT.md](COLLECTION_AUDIT.md) compares all labs.

## Check that the right file ran

Open the **Logs** tab after a backtest:

- The first line starts with `ID LAB` and the lab number.
- `FIRST SESSION` says `as requested`.
- The end shows `FINAL STATUS: COMPLETED`.

## Status

Tested on artificial prices, not yet on QuantConnect, except AEGIS V4, which ran in the cloud. There are no performance results.

For research and teaching; not investment advice.

## Data and validation

The projects target the basic QuantConnect Cloud service. QuantConnect lists [US fundamental data](https://www.quantconnect.com/data/morning-star-us-fundamentals) as free for cloud access. Plan limits and data availability can change. Lab 11 embeds historical deal terms from the notebook. See [COLLECTION_AUDIT.md](COLLECTION_AUDIT.md) for substitutions and validation status. Only AEGIS V4 was reported running in the cloud. The current versions still require cloud backtests.
