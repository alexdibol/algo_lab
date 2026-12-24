# Lab 14 - Optimal execution

Source notebook: `Lab_14_Market_Microstructure_and_Execution.ipynb`

## Strategy

Trade a large AAPL order between 11:00 and 13:00 with an Almgren-Chriss schedule, and score TWAP, VWAP, adaptive VWAP and POV on the same prices. The result is implementation shortfall in basis points.

## Data (free on QuantConnect)

AAPL minute trades and minute bid/ask quotes.

## Differences from the notebook

- Order-book depth (LOBSTER) is not available, so impact is estimated from minute flow and price changes.
- Five-minute child orders instead of one-minute, to save orders.
- It buys one day and sells the next, so the account's profit mostly reflects holding AAPL overnight. **Judge it by the shortfall statistics, not by the return.**
- Passive limit orders, machine-learning tilts and the stress simulator are not included.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `policy`: ac | twap | vwap | vwap_adaptive | pov
- `ticker`: AAPL
- `participation`: 0.10
- `urgency`: 1.5

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `impact_model.py`, `main.py`, `schedules.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
