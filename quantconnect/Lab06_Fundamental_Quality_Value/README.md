# Lab 06 - Fundamentals

Source notebook: `fundamentals_sp500_haiku.ipynb`

## Strategy

Score 200 S&P 500 companies each quarter on quality, value, improvement and discipline, against their own sector. Hold the best 40 in equal weights and keep a name until it falls below 60th.

## Data (free on QuantConnect)

SPY constituents, Morningstar fundamentals, daily equity bars.

## Differences from the notebook

- Morningstar statements replace SEC filings.
- Analyst ratings have no free source, so the *Fundamentals* score is used rather than *Fundamentals + analysts*.
- The lottery draws different companies than the notebook because identifiers differ.
- 2014 only collects year-ago statements; trading starts in 2015.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `strategy`: fundamentals | strongest | quality | value | improvement | discipline
- `n_universe`: 200
- `n_hold`: 40
- `sell_rank`: 60

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `main.py`, `qc_toolkit.py`, `scoring.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
