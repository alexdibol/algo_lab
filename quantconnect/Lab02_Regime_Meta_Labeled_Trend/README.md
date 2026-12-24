# Lab 02 - Regime-aware, meta-labeled trend

Source notebook: `Regime_Aware_Meta_Labeled_Technical_Ensemble_Claude.ipynb`

## Strategy

Seven trend indicators vote on the direction of SPY. A stacked model (LightGBM, extra trees, logistic regression) trained on triple-barrier labels estimates the chance that the trade works and sizes it. A turbulent regime cuts the position.

## Data (free on QuantConnect)

SPY daily bars only.

## Differences from the notebook

- Signal at the close, trade at the next open.
- The Claude overlay is not used: it was an audit layer, not the strategy.
- The unscaled fractionally differentiated price is dropped (it is a price level); its z-score is kept.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `use_meta`: 1 (0 = plain vote)
- `allow_short`: 1
- `prob_threshold`: 0.50

## Note

Refits once a year.

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `features.py`, `indicators.py`, `main.py`, `meta_model.py`, `qc_toolkit.py`, `regime.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
