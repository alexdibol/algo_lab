# Lab 08 - Yield curve trading

Source notebook: `Yield_Curve_Trading.ipynb`

## Strategy

Trade the 2s10s and 5s30s slopes and a factor-neutral 2s5s10s butterfly, sized by DV01. The signal is the average of carry, momentum, value and policy cycle.

## Data (free on QuantConnect)

ZT, ZF, ZN and ZB futures; LEAN's built-in policy rate.

## Differences from the notebook

- FRED yields are replaced by yields implied by futures prices, using an approximate maturity for each contract.
- The three-month bill is the Fed's primary credit rate less a fixed gap.
- The ridge, boosting and Claude layers are not included; this is the notebook's mainstream combination.
- $10 million account.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `signal`: combo | carry | momentum | value | policy

## Note

Nothing trades until about three years of futures history exist, from mid-2012.

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `curve_math.py`, `curve_signals.py`, `main.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
