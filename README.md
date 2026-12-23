# AI and Algorithmic Trading Labs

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

## Lab catalogue

Start with Lab 00 for the motivating question, work through Labs 01–14 for individual markets and implementation problems, and finish with the Lab 15 capstone. The links open the notebooks in Google Colab and the accompanying files on GitHub.

| Lab | Topic | Notebook | Monograph | Infographic |
|---|---|---|---|---|
| 00 | Where is alpha? The Fermi paradox of finance | — | — | [PNG](infographics/Where%20is%20alpha_%20The%20Fermi%20paradox.png) |
| 01 | Active index allocation · AEGIS | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/AEGIS_Agentic_Index_Strategy.ipynb) | [PDF](monographs/Lab_01_Indexing.pdf) | [PNG](infographics/AEGIS_infographic_landscape.png) |
| 02 | Technical indicators and regimes | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Regime_Aware_Meta_Labeled_Technical_Ensemble_Claude.ipynb) | [PDF](monographs/Lab_02_Technical.pdf) | [PNG](infographics/Technical_Meta_Labeling_Strategy_Infographic.png) |
| 03 | Fibonacci retracements | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Fibonacci_Retracements_Study.ipynb) | [PDF](monographs/Lab_03_Fibonacci.pdf) | [PNG](infographics/FIBONACCI%20INFOGRAPHICS.png) |
| 04 | Pairs trading | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/SP500_Pairs_Trading_Benchmark.ipynb) | [PDF](monographs/Lab_04_Pairs.pdf) | [PNG](infographics/SP500_Pairs_Trading_Infographic.png) |
| 05 | Commodity futures and regimes | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Commodity_Futures_Regime_Detection_Claude.ipynb) | [PDF](monographs/Lab_05_Commodities.pdf) | [PNG](infographics/Commodity%20Regimes%20Infographic.png) |
| 06 | Fundamental investing | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/fundamentals_sp500_haiku.ipynb) | [PDF](monographs/Lab_06_Fundamentals.pdf) | [PNG](infographics/Price_and_Strength_infographic_landscape.png) |
| 07 | News and sentiment | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/News_Trading_ML_Agentic_Claude.ipynb) | [PDF](monographs/Lab_07_News.pdf) | [PNG](infographics/Price_of_News_infographic_landscape.png) |
| 08 | Yield curve trading | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Yield_Curve_Trading.ipynb) | [PDF](monographs/Lab_08_Yield.pdf) | [PNG](infographics/Yield_curve_infographic.png) |
| 09 | Structured products | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Structured_Products_Index_Options.ipynb) | [PDF](monographs/Lab_09_Structuring.pdf) | [PNG](infographics/Shape_of_Return_infographic_landscape.png) |
| 10 | Credit and CDS indices | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Credit_Trading_CDS_ML_Agentic_Claude.ipynb) | [PDF](monographs/Lab_10_Credit.pdf) | [PNG](infographics/Price_of_Default_infographic_landscape.png) |
| 11 | Merger arbitrage | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Lab_11_Merger_Arbitrage.ipynb) | [PDF](monographs/Lab_11_Mergers.pdf) | [PNG](infographics/Price_of_a_Deal_infographic_landscape.png) |
| 12 | Long–short equity and factors | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Lab_12_Long_Short_Equity.ipynb) | [PDF](monographs/Lab_12_Factors.pdf) | [PNG](infographics/Anatomy_of_Equity_Alpha_infographic_landscape.png) |
| 13 | Volatility trading | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Lab_13_Volatility_Trading.ipynb) | [PDF](monographs/Lab_13_Volatility.pdf) | [PNG](infographics/Trading_Uncertainty_infographic_landscape.png) |
| 14 | Market microstructure and execution | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Lab_14_Market_Microstructure_and_Execution.ipynb) | [PDF](monographs/Lab_14_Microstructure.pdf) | [PNG](infographics/The_Cost_of_Trading_infographic_landscape.png) |
| 15 | Autonomous quantitative portfolio · capstone | [Colab](https://colab.research.google.com/github/alexdibol/algo_lab/blob/main/notebooks/Lab_15_Autonomous_Quantitative_Portfolio.ipynb) | [PDF](monographs/Lab_15_Discovery.pdf) | [PNG](infographics/Where_Is_Alpha_infographic_landscape.png) |

Lab 00 is represented here by its introductory infographic. The Lab 15 LaTeX source bundle is also available in [monographs/Lab_15_Discovery_Source.zip](monographs/Lab_15_Discovery_Source.zip).

## How to use the materials

1. Read the monograph for the economic question, terminology and literature.
2. Open the corresponding notebook in Colab. Review the setup instructions and data requirements before running the cells in order.
3. Compare the conventional benchmark with the machine-learning and language-model experiments where available.
4. Use the infographic to review the main ideas and discuss the evidence, limitations and possible improvements.

Some notebooks download substantial datasets or use external services. Check the notebook instructions for runtime, data access and optional API credentials. Store credentials in Colab Secrets and review any paid API usage before running model calls.

## Repository layout

- [notebooks/](notebooks/) — executable Jupyter and Google Colab notebooks.
- [monographs/](monographs/) — PDF handbooks and the Lab 15 source bundle.
- [infographics/](infographics/) — visual summaries for the lab sequence.

## Research and teaching scope

These materials are for education and research. Backtests depend on data quality, assumptions, costs and the evaluation design. Historical results provide no assurance of future returns. The collection does not authorize live trading or provide investment advice.
