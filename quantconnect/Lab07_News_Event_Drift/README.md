# Lab 07 - News event drift

Source notebook: `News_Trading_ML_Agentic_Claude.ipynb`

## Strategy

After a large abnormal move, wait one session, forecast the 20-day drift with gradient boosting, and hold the strongest signals with a market hedge.

## Data (free on QuantConnect)

The 500 most traded US stocks (monthly selection), daily bars, Morningstar filing dates, SPY.

## Differences from the notebook

- **The largest departure in the collection.** The bundle reads no news. An event is a move above 3% and 2.5 standard deviations.
- The headline's reason is replaced by a proxy: a recent company report, heavy volume, or neither. It only matters with `use_cells` = 1.
- The text model is dropped. The model the notebook froze (boosting on market features, 20 days) needs no text and is kept.
- At most three new positions a day, to save orders.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `hold_days`: 20
- `min_shock`: 2.5
- `use_cells`: 0
- `max_new_per_day`: 3
- `n_stocks`: 500

## Note

The Tiingo news feed was a paid add-on in the past and its status on the free plan is unclear, so it is not used. The first months only collect events; trading starts after 800 have finished.

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `drift_model.py`, `event_panel.py`, `main.py`, `qc_toolkit.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
