# QuantConnect implementations

These projects adapt the corresponding Colab notebooks for QuantConnect Cloud. They use data available in the basic service and use proxies or embedded teaching inputs when the notebook's original data is unavailable.

## Projects

| Lab | Project |
|---|---|
| 01 | [AEGIS Index Allocation](Lab01_AEGIS_Index_Allocation/) |
| 02 | [Regime Meta Labeled Trend](Lab02_Regime_Meta_Labeled_Trend/) |
| 03 | [Fibonacci Retracements](Lab03_Fibonacci_Retracements/) |
| 04 | [SP500 Pairs Trading](Lab04_SP500_Pairs_Trading/) |
| 05 | [Commodity Regime Detector](Lab05_Commodity_Regime_Detector/) |
| 06 | [Fundamental Quality Value](Lab06_Fundamental_Quality_Value/) |
| 07 | [News Event Drift](Lab07_News_Event_Drift/) |
| 08 | [Yield Curve Trading](Lab08_Yield_Curve_Trading/) |
| 09 | [Structured Index Payoffs](Lab09_Structured_Index_Payoffs/) |
| 10 | [Credit Style Blend](Lab10_Credit_Style_Blend/) |
| 11 | [Merger Arbitrage](Lab11_Merger_Arbitrage/) |
| 12 | [Long Short Factors](Lab12_Long_Short_Factors/) |
| 13 | [Volatility Risk Premium](Lab13_Volatility_Risk_Premium/) |
| 14 | [Optimal Execution](Lab14_Optimal_Execution/) |
| 15 | [Autonomous Portfolio](Lab15_Autonomous_Portfolio/) |

## Running a project

1. Create a Python project in QuantConnect Cloud.
2. Add `main.py` and all Python modules from the lab folder using the same filenames.
3. Follow the lab README for parameters and data assumptions, then run a backtest.

Lab 00 has no notebook or QuantConnect project. Data access and backtest limits depend on your QuantConnect plan. Lab 11 includes historical deal terms from the notebook. Lab 07 and Lab 10 use market proxies as described in their READMEs.
