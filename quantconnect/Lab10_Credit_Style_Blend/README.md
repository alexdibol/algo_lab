# Lab 10 - Credit style blend

Source notebook: `Credit_Trading_CDS_ML_Agentic_Claude.ipynb`

## Strategy

Five credit styles (carry, value, momentum, equity lead, compression) on high-yield credit with interest-rate risk hedged away, combined at a 5% risk target.

## Data (free on QuantConnect)

Daily bars of HYG, LQD, IEI, IEF, SPY; VIX index.

## Differences from the notebook

- CDX indices are not available, so the notebook's own ETF proxy is traded: long HYG, short 0.80 IEI.
- Moody's Baa spread (FRED) is replaced by the gap between fund distribution yields. It reacts more slowly than a quoted spread.
- VIX3M is estimated from the VIX, which affects only the stress exit.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `strategy`: blend | premium | stress_exit | carry | value | momentum | equity_lead | compression

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `credit_signals.py`, `main.py`, `qc_toolkit.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
