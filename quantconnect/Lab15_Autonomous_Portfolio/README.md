# Lab 15 - Autonomous portfolio

Source notebook: `Lab_15_Autonomous_Quantitative_Portfolio.ipynb`

## Strategy

Run twelve strategies as virtual books, allocate capital by equal risk contribution at a 5% volatility target, and pass every allocation through a risk gate: risk share, volatility, gross exposure, beta and drawdown.

## Data (free on QuantConnect)

Daily bars of 23 ETFs and the 100 largest S&P 500 members; SPY constituents; VIX index.

## Differences from the notebook

- Nine strategies are rebuilt on ETFs. Merger arbitrage (MNA), the volatility premium (short VIXY), structured products (PBP) and fundamentals (IWD, IWF, QUAL) are fund proxies.
- Pairs, news and factor strategies use the 100 largest members. They receive capital after one year of virtual returns.
- The default window is 2017 to 2025, because the orders of twelve strategies fill the order limit in about nine years.
- Orders go out every tenth session and at each month start, to save orders; the virtual books update daily.
- The equal-risk rule and the 12-month tilt are included; ML forecasts and the Claude committee are not.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `allocation`: erc | trend_tilt | equal
- `trade_every`: 10 (1 = daily; shorten the dates)

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `allocator.py`, `etf_sleeves.py`, `main.py`, `qc_toolkit.py`, `stock_sleeves.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
