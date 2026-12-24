# Lab 12 - Long-short equity

Source notebook: `Lab_12_Long_Short_Equity.ipynb`

## Strategy

Each month, combine value, momentum, quality, investment and size into one score. Go long the best and short the worst S&P 500 companies, neutral to beta, size and sector.

## Data (free on QuantConnect)

SPY constituents, Morningstar fundamentals, daily equity bars.

## Differences from the notebook

- Fama-French factor data is not in QuantConnect, so size exposure uses market value and residuals use a market model.
- About 30 names enter per side instead of the whole index, to save orders.
- Moves half-way to the new book each month, one of the speeds tested in the notebook.
- The machine-learning scores are not included.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `score`: five_style | price | momentum | value | quality | investment | size | defensive | reversal
- `names_per_side`: 30
- `speed`: 0.5
- `leg_exposure`: 0.90

## Note

Neutrality is exact for each new book; blending with last month's book leaves small residual exposures.

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `factor_scores.py`, `main.py`, `qc_toolkit.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
