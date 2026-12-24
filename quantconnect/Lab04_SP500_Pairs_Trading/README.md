# Lab 04 - S&P 500 pairs trading

Source notebook: `SP500_Pairs_Trading_Benchmark.ipynb`

## Strategy

Every six months, test all same-sector pairs in a random draw of 200 index members over the past year. Trade the 20 most cointegrated: open at 2 standard deviations, close at the mean, stop at 4.

## Data (free on QuantConnect)

SPY constituents, Morningstar sector codes, daily equity bars.

## Differences from the notebook

- Membership is point-in-time, which removes the survivorship bias the notebook warns about.
- Morningstar sectors replace GICS sectors.
- Kalman, clustering, PCA and Claude variants are not included; the notebook's baseline and two alternatives are.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `method`: coint | distance | correlation
- `n_stocks`: 200
- `n_pairs`: 20
- `gross`: 1.0

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `main.py`, `pair_math.py`, `pair_trade.py`, `qc_toolkit.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
