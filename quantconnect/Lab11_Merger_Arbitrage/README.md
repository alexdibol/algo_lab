# Lab 11 - Merger arbitrage

Source notebook: `Lab_11_Merger_Arbitrage.ipynb`

## Strategy

Buy targets after the announcement when the spread pays at least 4% a year over cash and is not above 12%. In stock deals, short the acquirer in the agreed ratio. 2% of capital per deal.

## Data (free on QuantConnect)

The notebook's table of 247 deals (in `deals.py`) and daily bars, including companies that were later delisted.

## Differences from the notebook

- Deal terms are typed into the bundle because QuantConnect has no deal feed. The strategy therefore runs only from March 2015 to March 2017.
- Tickers are resolved as of the announcement date.
- Outcomes are read only after their public date.
- Idle cash earns nothing. The random-forest and Claude reviews are not included; the notebook found the market price beat every model.

## Parameters

Set these in the project's parameter panel, or leave the defaults.

- `rule`: spread_rule | every_deal | cash_deals | stock_deals | hazard
- `weight`: 0.02

## Note

To extend it, add rows to `deals.py`.

## Run it

1. Create a new Python project in QuantConnect.
2. Add these files with exactly these names: `deal_book.py`, `deals.py`, `main.py`, `qc_toolkit.py`.
3. Press **Backtest**.

This code was checked on simulated data, not on QuantConnect. For research and teaching; not investment advice.
