# Lab 13 - Volatility risk premium

Source notebook: `Lab_13_Volatility_Trading.ipynb`

## Strategy

Each month, compare the implied volatility of at-the-money SPY options with a HAR + VIX forecast. Sell the straddle when options look dear, buy it when cheap, and hedge the delta daily.

## Data (free on QuantConnect)

SPY shares and SPY options at minute resolution; VIX index.

## Differences from the notebook

- Real QuantConnect quotes replace the notebook's public option archive; history starts in 2012 instead of 2008.
- Realised variance uses daily ranges plus overnight gaps.
- GJR-GARCH is not included; HAR + VIX, boosting and their average are.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `mode`: rule | short | short_wings | long | scaled
- `forecast`: har_vix | boosting | average
- `band`: 0.05
- `notional`: 1.0

## Note

Short straddles can lose heavily in one day. `short_wings` caps that loss.

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `main.py`, `option_tools.py`, `qc_toolkit.py`, `vol_models.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
