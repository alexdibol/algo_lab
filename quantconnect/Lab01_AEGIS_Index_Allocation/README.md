# Lab 01 - AEGIS index allocation

Source notebook: `AEGIS_Agentic_Index_Strategy.ipynb`

## Strategy

Long-only allocation across ten index ETFs. A hidden Markov model reads the market regime, LightGBM plus Ridge rank the assets, a committee sets tilts, Black-Litterman blends the views, and a convex program picks weights under a 10% volatility budget.

## Data (free on QuantConnect)

Daily bars of SPY, QQQ, IWM, DIA, EFA, EEM, TLT, IEF, GLD, BIL, HYG, LQD; VIX index; LEAN's built-in policy rate.

## Differences from the notebook

- VIX3M is replaced by an estimate: a point between today's VIX and its one-year median (`features.synthetic_term`).
- Treasury yield indices are replaced by yield moves inferred from IEF.
- The Claude committee is replaced by the notebook's own rule-based committee.
- Weekly rebalancing instead of daily, to save orders. Orders fill at the next open, not the next close.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `rebalance_days`: 5 (1 = daily, as in the notebook)

## Note

Model refits take most of the run time.

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `alpha_model.py`, `committee.py`, `config.py`, `features.py`, `main.py`, `optimizer.py`, `qc_toolkit.py`, `regime.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
