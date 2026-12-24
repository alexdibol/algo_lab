# Lab 05 - Commodity regime detector (CIRD)

Source notebook: `Commodity_Futures_Regime_Detection_Claude.ipynb`

## Strategy

A Bayesian filter estimates whether each commodity is in an up, flat or down regime. The slope of the futures curve is the prior. The probability gap sets the position, scaled to equal risk per market.

## Data (free on QuantConnect)

CME, CBOT, NYMEX and COMEX futures, hourly and daily, from May 2009.

## Differences from the notebook

- 17 of the 22 markets. Gasoil, coffee, cocoa, sugar and cotton trade on ICE, which I could not confirm as free.
- The eight leading detectors that the notebook froze on 1991-2009 data are used with their weights; four minor ones were not printed in the notebook and are left out.
- Curve slopes use typical contract spacing and are refreshed weekly.
- No-trade band 20% instead of 10%, to save orders.
- $10 million account, because contracts are full size. `portfolio_scale` 2 doubles the notebook's average exposure.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `signal`: cird | carry | long_only
- `market_vol`: 0.10
- `portfolio_scale`: 2.0

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `detector.py`, `main.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
