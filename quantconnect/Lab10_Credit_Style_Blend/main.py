# LAB 10 - Five-style blend in high-yield credit (carry, value, momentum, equity lead, compression)
# Source notebook: Credit_Trading_CDS_ML_Agentic_Claude.ipynb. Data: HYG, LQD, IEI, IEF, SPY and the VIX index.
from AlgorithmImports import *
import pandas as pd
from credit_signals import positions, blend_weights
from qc_toolkit import PriceStore, Executor

TRADED = ["HYG", "LQD", "IEI", "IEF"]
MODES = {"blend": "blend", "premium": "Premium", "stress_exit": "Premium + stress exit", "carry": "Carry", "value": "Value",
         "momentum": "Momentum", "equity_lead": "Equity lead", "compression": "Compression"}


class CreditStyleBlend(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2010, 1, 4)
        self.set_end_date(2025, 12, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.mode = MODES[self.get_parameter("strategy", "blend")]

        self.symbols = {t: self.add_equity(t, Resolution.DAILY).symbol for t in TRADED + ["SPY"]}
        vix = self.add_index("VIX", Resolution.DAILY).symbol
        self.set_benchmark(self.symbols["HYG"])
        start = datetime(2002, 8, 1)                                    # LQD and IEF exist since July 2002
        self.total = PriceStore(self, self.symbols, start, mode=DataNormalizationMode.ADJUSTED)       # with distributions
        self.price = PriceStore(self, self.symbols, start, mode=DataNormalizationMode.SPLIT_ADJUSTED)  # without them
        self.vix = PriceStore(self, {"VIX": vix}, start)
        self.executor = Executor(self, min_trade=0.01)
        self.schedule.on(self.date_rules.every_day(self.symbols["SPY"]), self.time_rules.at(8, 0), self.trade)

    def trade(self):
        for s in (self.total, self.price, self.vix):
            s.update()
        total = self.total.frame()
        price = self.price.frame().reindex(total.index)
        vix = self.vix.frame()["VIX"].reindex(total.index).ffill()
        if "HYG" not in total or total["HYG"].count() < 500:
            return
        cash = pd.Series([self.risk_free_interest_rate_model.get_interest_rate(d.to_pydatetime()) / 252 for d in total.index[-3000:]],
                         total.index[-3000:]).reindex(total.index).bfill()
        pos, beta, ret = positions(total, price, vix, cash)
        weights, styles = blend_weights(pos, beta, ret, self.mode)
        equity = float(self.portfolio.total_portfolio_value)
        gap = sum(abs(w - float(self.portfolio[self.symbols[t]].holdings_value) / equity) for t, w in weights.items())
        if gap > max(0.25 * sum(abs(w) for w in weights.values()), 0.10):       # no-trade band; the package trades as a whole
            self.executor.rebalance({self.symbols[t]: w for t, w in weights.items()}, self.mode)
        for k, x in styles.items():
            self.plot("Style positions", k, float(x))
        self.plot("Net credit", "HY package", weights["HYG"])
