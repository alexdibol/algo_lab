# Lab 02: Regime-aware, meta-labeled trend

Version V2.0 | One file, `main.py` (31.7 KB) | Source notebook: `Regime_Aware_Meta_Labeled_Technical_Ensemble_Claude.ipynb`

## Strategy

Seven trend indicators vote on the direction of SPY. A stacked model (LightGBM, extra trees, logistic regression) trained on triple-barrier labels estimates the chance that the trade works and sizes it. A turbulent regime cuts the position.

## Method

| Layer | What this file does |
|---|---|
| Financial | Seven-indicator trend vote on SPY, long or short, at a 15% volatility target. |
| Statistical | Three-state Gaussian hidden Markov model for turbulence; triple-barrier labels weighted by uniqueness. |
| Machine learning | LightGBM, extra trees and logistic regression, stacked, estimate the chance that a trade works. |
| Agentic | None. The notebook's Claude overlay audited decisions and is not included. |

## Data and libraries

- **Data:** SPY daily bars only. No API key, download or paid feed.
- **Libraries:** NumPy, Pandas, SciPy, hmmlearn, LightGBM, scikit-learn. They are imported inside `initialize()`; if one fails, the error names it.

## Differences from the notebook

- Signal at the close, trade at the next open.
- The Claude overlay is not used: it was an audit layer, not the strategy.
- The unscaled fractionally differentiated price is dropped (it is a price level); its z-score is kept.

## Settings

| Setting | Value |
|---|---|
| Backtest | 2010-01-04 to 2025-12-31 |
| Capital | $1,000,000 |
| Trading | daily decision, trades above 1% of equity |
| Training | once a year |
| Window | rolling 10 years |
| Orders | 1,338 in the simulator; budget 9,500; free accounts stop at 10,000 |
| Computing load | High |

Project parameters (optional):

- `use_meta`: 1 (0 = plain vote)
- `allow_short`: 1
- `prob_threshold`: 0.50

## Install

1. In QuantConnect, create a new Python project.
2. Delete everything in the default `main.py`.
3. Paste this `main.py`, save, and press **Backtest**.

Then open the **Logs** tab. The first line must start with `ID LAB 02`, `FIRST SESSION` must say `as requested`, and the end must show `FINAL STATUS: COMPLETED`. If the first line is missing, another file is running.

## Validation

| Stage | Status |
|---|---|
| Source reviewed | Done |
| Syntax validated | Passed on Python 3.11 |
| Discovery validated | Passed in a test loader with all scientific libraries blocked during import; not tested in the cloud |
| Dependencies verified | Passed with the versions in QuantConnect's published build file, locally |
| Smoke test on QuantConnect | **Not done** |
| Full backtest on QuantConnect | **Not done** |
| Full window on artificial prices | Passed: 4,173 sessions, 1,338 orders, no errors |
| Financially reviewed | Chronology and order logic reviewed; results on real data not reviewed |

Artificial prices test the mechanics only. They say nothing about performance.

## Known limits

- One traded asset, so results depend heavily on a few trends.
- Refits once a year.
- Real order counts will differ from the simulator. If the log shows `ORDER BUDGET EXHAUSTED`, shorten the dates.

For research and teaching; not investment advice.
