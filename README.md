# AI and Algorithmic Trading Labs

[Explore the interactive lab catalogue](https://alexdibol.github.io/algo_lab/)

**From financial research to executable strategies, machine learning and language-model-assisted investment research.**

This collection teaches algorithmic trading through a sequence of market investigations. Each lab pairs the relevant literature with a practical modelling problem, then explores how conventional algorithms, machine learning and generative language models can contribute to investment research.

The journey begins with the question **Where is alpha?** and culminates in a quantitative portfolio research system. Along the way, the labs examine equities, rates, credit, commodities, options and the mechanics of trading itself.

## The central lesson

Persistent, risk-adjusted alpha is difficult to establish. Markets contain an immense number of possible trades, yet an apparent advantage must survive independent testing, familiar risk exposures, trading costs, capacity limits and changing conditions.

That difficulty is also informative. Competition, information flows and arbitrage can erode readily exploitable mispricing. Investors can still earn systematic risk premia, and genuine opportunities may exist. The challenge is to distinguish those sources of return from evidence of durable skill.

The practical goal is a portfolio of **well-researched, implementable and carefully governed strategies**. Execution quality, risk management and the discipline to reject weak ideas matter alongside the search for returns.

## The teaching progression

The monographs and notebooks share a research-led approach. The literature supplies the foundation, followed by three stages of modelling and analysis.

| Stage | What students examine |
|---|---|
| Research and literature | The economic mechanism, established findings, assumptions and competing explanations. |
| 1 · Traditional algorithms | Transparent rules and mathematical models implemented in code, providing a benchmark for comparison. |
| 2 · Machine learning | Statistical learning methods for estimation, classification, forecasting or regime detection, evaluated against the benchmark. |
| 3 · Generative language models | Language-model assistance for tasks such as interpreting information, critiquing hypotheses or supporting a bounded research process. |

The depth of each layer varies by lab. Some experiments are optional or depend on external data and model access. The notebooks document the implementation and its limitations.

## What to look for in the results

- **Economic rationale** — What could cause the opportunity to exist, and who bears the risk?
- **Evidence** — Does the result survive chronological out-of-sample testing, sensible benchmarks and the effects of repeated experimentation?
- **Implementation** — What remains after spreads, fees, financing, market impact and constraints on position size?
- **Risk** — How do drawdowns, exposures, liquidity and performance change across market conditions?
- **Governance** — What decisions can an AI component support, how are its outputs checked, and where is human review needed?

A better forecast can be useful without producing a better net trading result. Lab 15 brings the earlier questions together and asks whether a disciplined process for finding, evaluating and combining strategies can add value.

## QuantConnect implementations

The [QuantConnect collection](quantconnect/) adapts the Colab notebooks for the QuantConnect environment. Each lab folder contains a `main.py`, supporting Python modules where needed, and instructions for running the project.

The adaptations use data available through QuantConnect's basic cloud service and substitute proxies where the notebook's original inputs are unavailable. For example, Lab 07 uses market events in place of news text and Lab 10 uses ETFs in place of CDX indices. Lab 11 includes historical deal terms from the notebook because QuantConnect does not supply a deal feed. These terms are embedded in the project and do not require a separate data subscription.

Data availability and backtest limits depend on the QuantConnect plan. Review each lab's README for its inputs, assumptions and differences from the notebook. The implementations cover Labs 01–15. Lab 00 has no notebook or QuantConnect implementation.

## Lab catalogue

Start with Lab 00 for the motivating question, work through Labs 01–14 for individual markets and implementation problems, and finish with the Lab 15 capstone. The links open notebooks in Google Colab, monographs and infographics on GitHub, and English audio classes on Google Drive. The audio files are hosted in the author's Google Drive because of their size and are not stored in this GitHub repository. Drive may require sign-in and file access permission.

| Lab | Topic | Notebook | Monograph | Infographic | QuantConnect | Audio class |
|---|---|---|---|---|---|---|
| 00 | Where is alpha? The Fermi paradox of finance | — | [PDF](monographs/Lab_00_alpha.pdf) | [PNG](infographics/Where%20is%20alpha_%20The%20Fermi%20paradox.png) | — | [Listen](https://drive.google.com/file/d/1TCXwyufbClINjONZt6ki0ydoSZ6v9KFL/view?usp=drivesdk) |
| 01 | Active index allocation · AEGIS | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/AEGIS_Agentic_Index_Strategy.ipynb) | [PDF](monographs/Lab_01_Indexing.pdf) | [PNG](infographics/AEGIS_infographic_landscape.png) | [Python](quantconnect/Lab01_AEGIS_Index_Allocation/) | [Listen](https://drive.google.com/file/d/1POxPxFEgomLBOYe3Udz13NYB2VMa_Ulc/view?usp=drivesdk) |
| 02 | Technical indicators and regimes | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Regime_Aware_Meta_Labeled_Technical_Ensemble_Claude.ipynb) | [PDF](monographs/Lab_02_Technical.pdf) | [PNG](infographics/Technical_Meta_Labeling_Strategy_Infographic.png) | [Python](quantconnect/Lab02_Regime_Meta_Labeled_Trend/) | [Listen](https://drive.google.com/file/d/1FF_7844wBGja8T4fMa0eYEdX-3ua1zzI/view?usp=drivesdk) |
| 03 | Fibonacci retracements | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Fibonacci_Retracements_Study.ipynb) | [PDF](monographs/Lab_03_Fibonacci.pdf) | [PNG](infographics/FIBONACCI%20INFOGRAPHICS.png) | [Python](quantconnect/Lab03_Fibonacci_Retracements/) | [Listen](https://drive.google.com/file/d/1sWA7Ht0aYDuvHHSa9GDuQYNc-FO9DXBR/view?usp=drivesdk) |
| 04 | Pairs trading | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/SP500_Pairs_Trading_Benchmark.ipynb) | [PDF](monographs/Lab_04_Pairs.pdf) | [PNG](infographics/SP500_Pairs_Trading_Infographic.png) | [Python](quantconnect/Lab04_SP500_Pairs_Trading/) | [Listen](https://drive.google.com/file/d/12W3-w9FKMFAZH0MB-CZPJseNLa549S6y/view?usp=drivesdk) |
| 05 | Commodity futures and regimes | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Commodity_Futures_Regime_Detection_Claude.ipynb) | [PDF](monographs/Lab_05_Commodities.pdf) | [PNG](infographics/Commodity%20Regimes%20Infographic.png) | [Python](quantconnect/Lab05_Commodity_Regime_Detector/) | [Listen](https://drive.google.com/file/d/1W_xAxI7G2DeXr4dP-n_nFvlUQqWriMY5/view?usp=drivesdk) |
| 06 | Fundamental investing | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/fundamentals_sp500_haiku.ipynb) | [PDF](monographs/Lab_06_Fundamentals.pdf) | [PNG](infographics/Price_and_Strength_infographic_landscape.png) | [Python](quantconnect/Lab06_Fundamental_Quality_Value/) | [Listen](https://drive.google.com/file/d/1NZ4MVvH_1r6z7v0eGTFmcm_dG--dZoG8/view?usp=drivesdk) |
| 07 | News and sentiment | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/News_Trading_ML_Agentic_Claude.ipynb) | [PDF](monographs/Lab_07_News.pdf) | [PNG](infographics/Price_of_News_infographic_landscape.png) | [Python](quantconnect/Lab07_News_Event_Drift/) | [Listen](https://drive.google.com/file/d/1QRfwGEJmwrkuyzq-HeQlPmIOjxDlMk9f/view?usp=drivesdk) |
| 08 | Yield curve trading | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Yield_Curve_Trading.ipynb) | [PDF](monographs/Lab_08_Yield.pdf) | [PNG](infographics/Yield_curve_infographic.png) | [Python](quantconnect/Lab08_Yield_Curve_Trading/) | [Listen](https://drive.google.com/file/d/19KlVIAwbUnS05YLEw1BoTwa0TacgveqB/view?usp=drivesdk) |
| 09 | Structured products | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Structured_Products_Index_Options.ipynb) | [PDF](monographs/Lab_09_Structuring.pdf) | [PNG](infographics/Shape_of_Return_infographic_landscape.png) | [Python](quantconnect/Lab09_Structured_Index_Payoffs/) | [Listen](https://drive.google.com/file/d/1jGjqrKWZ5aNIhb4NNc856STT4gb9SVLQ/view?usp=drivesdk) |
| 10 | Credit and CDS indices | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Credit_Trading_CDS_ML_Agentic_Claude.ipynb) | [PDF](monographs/Lab_10_Credit.pdf) | [PNG](infographics/Price_of_Default_infographic_landscape.png) | [Python](quantconnect/Lab10_Credit_Style_Blend/) | [Listen](https://drive.google.com/file/d/1HkIc83OMMMD2R4WbD9zYPHmVkSleG0aI/view?usp=drivesdk) |
| 11 | Merger arbitrage | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Lab_11_Merger_Arbitrage.ipynb) | [PDF](monographs/Lab_11_Mergers.pdf) | [PNG](infographics/Price_of_a_Deal_infographic_landscape.png) | [Python](quantconnect/Lab11_Merger_Arbitrage/) | [Listen](https://drive.google.com/file/d/1843F3-SZgIYaeyax3QDgB1DysY4sKwdy/view?usp=drivesdk) |
| 12 | Long–short equity and factors | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Lab_12_Long_Short_Equity.ipynb) | [PDF](monographs/Lab_12_Factors.pdf) | [PNG](infographics/Anatomy_of_Equity_Alpha_infographic_landscape.png) | [Python](quantconnect/Lab12_Long_Short_Factors/) | [Listen](https://drive.google.com/file/d/1it8XjbmMlOZ10cMZ2tLkRbBZa-j9r28O/view?usp=drivesdk) |
| 13 | Volatility trading | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Lab_13_Volatility_Trading.ipynb) | [PDF](monographs/Lab_13_Volatility.pdf) | [PNG](infographics/Trading_Uncertainty_infographic_landscape.png) | [Python](quantconnect/Lab13_Volatility_Risk_Premium/) | [Listen](https://drive.google.com/file/d/14jvIuSDP8H9C_jIM3E4I821OWay5j_1M/view?usp=drivesdk) |
| 14 | Market microstructure and execution | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Lab_14_Market_Microstructure_and_Execution.ipynb) | [PDF](monographs/Lab_14_Microstructure.pdf) | [PNG](infographics/The_Cost_of_Trading_infographic_landscape.png) | [Python](quantconnect/Lab14_Optimal_Execution/) | [Listen](https://drive.google.com/file/d/10K2RVV2jLtr7zMvaM-T44fvKYQOtV-Oi/view?usp=drivesdk) |
| 15 | Autonomous quantitative portfolio · capstone | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Lab_15_Autonomous_Quantitative_Portfolio.ipynb) | [PDF](monographs/Lab_15_Discovery.pdf) | [PNG](infographics/Where_Is_Alpha_infographic_landscape.png) | [Python](quantconnect/Lab15_Autonomous_Portfolio/) | [Listen](https://drive.google.com/file/d/1mQMsYfVK_C6KSg8I6kvup2DcrO7pI9Ym/view?usp=drivesdk) |

Lab 00 introduces the question through its monograph, infographic and audio class. It has no notebook.

## How to use the materials

1. Read the monograph for the economic question, terminology and literature.
2. Open the corresponding notebook in Colab. Review the setup instructions and data requirements before running the cells in order.
3. Compare the conventional benchmark with the machine-learning and language-model experiments where available.
4. Use the infographic to review the main ideas and discuss the evidence, limitations and possible improvements.
5. Listen to the English audio class for a spoken discussion of the lab.
6. Open the QuantConnect folder to run the adapted Python project in QuantConnect Cloud. Add the supporting modules alongside `main.py` and follow the lab README.

Some notebooks download substantial datasets or use external services. Check the notebook instructions for runtime, data access and optional API credentials. Store credentials in Colab Secrets and review any paid API usage before running model calls.

## Repository layout

- [notebooks/](notebooks/) — executable Jupyter and Google Colab notebooks.
- [monographs/](monographs/) — PDF handbooks and the Lab 15 source bundle.
- [infographics/](infographics/) — visual summaries for the lab sequence.
- [quantconnect/](quantconnect/) — QuantConnect adaptations for Labs 01–15.
- [docs/](docs/) — the GitHub Pages landing page and searchable catalogue.
- [LICENSE](LICENSE) — MIT license.

English audio classes are linked from the catalogue above and hosted on Google Drive due to file size.

## Authorship and use of AI

AI tools assisted in preparing parts of the explanations, code, visuals and audio classes. Alejandro Reynoso retains editorial agency and control and is responsible for the content, its structure and its quality. The author determines the teaching objectives and the final selection and organization of the material.

## Research and teaching scope

These materials are for education and research. Backtests depend on data quality, assumptions, costs and the evaluation design. Historical results provide no assurance of future returns. The collection does not authorize live trading or provide investment advice.

## License

The repository is distributed under the [MIT License](LICENSE).

Copyright © 2026 Alejandro Reynoso.
