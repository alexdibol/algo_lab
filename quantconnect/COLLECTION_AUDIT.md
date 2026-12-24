# Collection audit

24 December 2026. All 15 laboratories were rebuilt as one self-contained `main.py` each, on the AEGIS V4 architecture. The repository inventory is Labs 01 to 15; Lab 00 has no notebook.

## Main findings

- **No lab except AEGIS V4 has been run on QuantConnect.** The development agent had no access to the cloud. Everything else below was tested locally with artificial prices.
- **The restructuring changed no trades.** With identical settings, each new file placed exactly the same orders as its predecessor in the simulator (Lab 01 against the V4 file). Settings that did change are listed in each `CHANGELOG.md`.
- **The V4 file is larger than the free plan allows.** It has 34.4 KB and the free limit is 32 KB per file. Students on the free plan may not be able to save it. V4.1 fits.
- **LEAN's own source code explains the discovery error.** The message "Please ensure that one class inherits from QCAlgorithm" appears when the file was imported completely but no algorithm class was recognised. A library that fails to import gives a different message, such as `No module named ...`. So the V3 failure was probably not an import failure; its cause remains unknown.
- **`except Exception` may not work as expected.** Some LEAN versions replace Python's `Exception` with the .NET class, which does not catch Python errors. Every file now restores the Python one.

## Architecture, data and trading

| Lab | File | Data | Libraries | Trading | Training | Window |
|---|---|---|---|---|---|---|
| 01 AEGIS index allocation | 31.4 KB | ETFs, VIX, policy rate | NumPy, Pandas, SciPy, hmmlearn, LightGBM, scikit-learn, CVXPY | every 10 sessions | LightGBM + Ridge every 3 months, HMM every 6 | rolling 8 years |
| 02 Regime-aware, meta-labeled trend | 31.7 KB | SPY | NumPy, Pandas, SciPy, hmmlearn, LightGBM, scikit-learn | daily decision, trades above 1% of equity | once a year | rolling 10 years |
| 03 Fibonacci retracements | 20.1 KB | 12 ETFs, hourly | NumPy, Pandas | orders refreshed daily, stops watched hourly | none | 14-day ATR, swings up to 250 days |
| 04 S&P 500 pairs trading | 19.4 KB | SPY constituents, Morningstar sectors | NumPy, Pandas, statsmodels | daily check, trades only when a pair opens or closes | new pairs every 126 sessions | 252-day formation window |
| 05 Commodity regime detector (CIRD) | 17.8 KB | US futures | NumPy, Pandas | daily at 11:00, 20% no-trade band | filter updated daily, nothing refitted | recursive, constant memory |
| 06 Fundamental quality and value | 16.7 KB | SPY constituents, Morningstar | NumPy, Pandas | quarterly | none (equal weights, nothing fitted) | 5 quarterly snapshots |
| 07 News-event drift | 21.8 KB | US stocks, filing dates | NumPy, Pandas, scikit-learn | daily, at most 3 new positions | quarterly | last 12,000 finished events |
| 08 Yield-curve trading | 18.4 KB | Treasury futures, policy rate | NumPy, Pandas | daily decision at 11:00, 25% trade band | butterfly weights monthly (PCA) | rolling 1,000 days |
| 09 Structured index payoffs | 22.7 KB | SPY options, VIX | NumPy, Pandas, scikit-learn, SciPy | monthly at option expiry | once a year (Ridge + boosting) | rolling 15 years |
| 10 Credit style blend | 19.4 KB | ETFs, VIX | NumPy, Pandas | daily decision, 25% no-trade band | none (rolling statistics) | rolling 3,300 days |
| 11 Merger arbitrage | 29.1 KB | US stocks incl. delisted | NumPy, Pandas | deals checked daily, new positions every 5 sessions | hazard estimates updated weekly (optional rule) | all resolved deals |
| 12 Long-short equity factors | 20.7 KB | SPY constituents, Morningstar | NumPy, Pandas | monthly, half-way to the new book | none (ranks and projections) | rolling 5 years |
| 13 Volatility risk premium | 21.5 KB | SPY options, VIX | NumPy, Pandas, scikit-learn, SciPy | monthly straddle, daily delta hedge | monthly (HAR regression + boosting) | rolling 15 years |
| 14 Optimal execution | 17.5 KB | AAPL minute quotes | NumPy | 24 five-minute child orders a day | impact and volume profile recalibrated daily | rolling 20 days |
| 15 Autonomous portfolio | 29.4 KB | ETFs, SPY constituents, VIX | NumPy, Pandas, scikit-learn | every 10 sessions and at month start | covariance and allocation monthly | rolling 504 days (covariance), 1,000 (signals) |

All 15 are standalone; there are no exceptions. No training window grows without limit, except Lab 11's optional hazard rule, which uses all resolved deals.

## Orders, substitutions and validation

| Lab | Orders (simulator) | Computing | Main substitution | Discovery | QuantConnect smoke test | QuantConnect full backtest |
|---|---:|---|---|---|---|---|
| 01 | 655 | High | VIX3M and yields estimated; committee is rules | Local: passed | V4: reported working; V4.1 not done | Not done |
| 02 | 1,338 | High | Claude overlay omitted | Local: passed | Not done | Not done |
| 03 | 5,982 | Medium | 12 ETFs for 45 instruments | Local: passed | Not done | Not done |
| 04 | 4,168 | Medium | Morningstar sectors; ML variants omitted | Local: passed | Not done | Not done |
| 05 | 6,456 | Medium | 17 of 22 markets | Local: passed | Not done | Not done |
| 06 | 1,860 | Low | Morningstar for SEC filings; no analyst ratings | Local: passed | Not done | Not done |
| 07 | 2,891 | High | No news read; price shocks instead | Local: passed | Not done | Not done |
| 08 | 1,849 | Medium | Yields implied from futures | Local: passed | Not done | Not done |
| 09 | 357 | Low | SPY options for index options; issuer notes omitted | Local: passed | Not done | Not done |
| 10 | 7,064 | Medium | HYG and IEI for CDX | Local: passed | Not done | Not done |
| 11 | 559 | Low | Deal table inside the file; 2015-2017 only | Local: passed | Not done | Not done |
| 12 | 6,521 | Medium | No Fama-French data; 30 names per side | Local: passed | Not done | Not done |
| 13 | 3,585 | Medium | GJR-GARCH omitted | Local: passed | Not done | Not done |
| 14 | 7,512 | Low | Impact from minute bars, no order book | Local: passed | Not done | Not done |
| 15 | 6,606 | High | Several strategies are fund proxies | Local: passed | Not done | Not done |

The budget is 9,500 orders and free accounts stop at 10,000. Real prices will give different counts.

## Labs that need attention

- **Heaviest to compute:** Labs 01, 02, 07 and 15. If one hits a time limit, shorten its dates first.
- **Data to confirm on a free account:** Labs 04, 06, 07 and 12 use Morningstar data, and Lab 15 uses SPY constituents, as do Labs 04, 06 and 12. QuantConnect's documentation says the free tier has cloud access to its datasets, but no explicit price statement for Morningstar was found.
- **Cannot be reproduced faithfully with free data:** Lab 07 (no headlines), Lab 10 (no CDX), Lab 11 (no deal feed after March 2017), Lab 14 (no order book).

## Tests performed

| Test | Result |
|---|---|
| Syntax, Python 3.11 | 15 of 15 passed |
| Exactly one algorithm class found, with all scientific libraries blocked during import | 15 of 15 passed |
| Libraries at the versions in QuantConnect's published build file | 15 of 15 loaded |
| Orders compared with the previous version, same settings | 15 of 15 identical (80 to 1,000 sessions; Lab 11 complete) |
| Full test window on artificial prices | 15 of 15 completed without errors, to the requested end date |
| Order limit forced early | 15 of 15 closed every position and stopped |
| Alternative parameter modes | 52 runs, no errors |
| Log size for a full window | Largest: Lab 09 with 5.2 KB; the cap is 9 KB |
| Repeated runs (Labs 01, 07, 09, 13) | Identical orders both times |
| Check against QuantConnect's published API definitions | No unknown methods; remaining messages concern Python typing |

One defect was found and fixed during these tests: the first single-file build of Lab 03 used pandas without loading it.

## What you need to do

1. Run Lab 10 or Lab 06 first: both are light and use different data.
2. In the **Logs** tab, check the first line, `FIRST SESSION ... as requested`, and `FINAL STATUS`.
3. Report the log of any lab that does not end with `COMPLETED`.

For research and teaching; not investment advice.
