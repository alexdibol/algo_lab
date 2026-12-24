# Lab 03 - Fibonacci retracements

Source notebook: `Fibonacci_Retracements_Study.ipynb`

## Strategy

Limit orders at the 38.2%, 50% and 61.8% retracements of swings that are confirmed without hindsight, in both directions. Target and stop are 1 ATR away; positions close after 20 sessions.

## Data (free on QuantConnect)

Hourly and daily bars of 12 US-listed ETFs.

## Differences from the notebook

- 45 Yahoo instruments become 12 ETFs, one or more per market family; foreign indices, futures, FX and crypto are represented by US-listed funds (FXE, GLD, USO, EWJ, EWW).
- Stops are checked on hourly bars, so a fast move can fill beyond 1 ATR.
- The machine-learning filter is left out: the notebook used it to study touches, not to trade.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `level_set`: fib | placebo_low | placebo_high (run all three: a real effect must beat both placebos)
- `swing_atr`: 3.0
- `risk_per_trade`: 0.0025

## Note

The notebook's own design expects little or no Fibonacci edge.

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `main.py`, `qc_toolkit.py`, `swing_tracker.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
