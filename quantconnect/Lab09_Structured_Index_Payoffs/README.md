# Lab 09 - Structured index payoffs

Source notebook: `Structured_Products_Index_Options.ipynb`

## Strategy

At each monthly expiry, forecast volatility, value five structures against real option prices, and hold the one with the highest certainty equivalent: index, covered call, cash-secured put, collar or put-spread collar.

## Data (free on QuantConnect)

SPY shares and SPY options at minute resolution; VIX index.

## Differences from the notebook

- Real option quotes replace the notebook's modelled option surface.
- American SPY options replace European index options; a daily check restores the shares after early assignment.
- SPY shares replace index futures.
- The one-year notes (autocallable, buffered and others) are not traded: they are issuer products with no listed market.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `structure`: auto | index | call | put | collar | putspread
- `forecast`: ml | vix

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `catalogue.py`, `main.py`, `option_tools.py`, `qc_toolkit.py`, `vol_forecast.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
