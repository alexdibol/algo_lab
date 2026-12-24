# LAB 15 - The autonomous portfolio: twelve strategies from the course, one risk budget, one risk gate
# Source notebook: Lab_15_Autonomous_Quantitative_Portfolio.ipynb. Data: US ETFs, SPY constituents, VIX index. All free.
from AlgorithmImports import *
from collections import defaultdict
import numpy as np
import pandas as pd
from allocator import allocate, estimates, risk_gate
from etf_sleeves import ETFS, build, sleeve_returns
from stock_sleeves import NAMES, StockSleeves
from qc_toolkit import Executor, PriceStore, sid


class AutonomousPortfolio(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2017, 1, 3)                                 # nine years fit the order budget
        self.set_end_date(2025, 12, 31)
        self.set_cash(5_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.universe_settings.resolution = Resolution.DAILY
        self.rule = self.get_parameter("allocation", "erc")             # erc (declared in advance) | trend_tilt | equal
        self.trade_every = self.get_parameter("trade_every", 10)         # sessions between order rounds (1 = daily); saves orders
        self.band, self.max_gross_assets, self.count = 0.10, 1.85, 0

        # Trade at the prices of the day (VIXY, UNG and USO had reverse splits, which make adjusted prices huge); signals use adjusted history
        self.symbols = {t: self.add_equity(t, Resolution.DAILY, data_normalization_mode=DataNormalizationMode.RAW).symbol for t in ETFS}
        self.spy = self.symbols["SPY"]
        self.set_benchmark(self.spy)
        vix = self.add_index("VIX", Resolution.DAILY).symbol
        start = datetime(2009, 6, 1)
        self.etfs, self.vix = PriceStore(self, self.symbols, start, mode=DataNormalizationMode.ADJUSTED), PriceStore(self, {"VIX": vix}, start)
        self.stocks, self.known, self.members = PriceStore(self, {"SPY": self.spy}, datetime(2011, 11, 1), mode=DataNormalizationMode.ADJUSTED), {"SPY": self.spy}, []
        self.big = []
        self.sleeves, self.alloc, self.month, self.peak = StockSleeves(), {}, None, 0.0
        self.executor = Executor(self, max_orders=9400, min_trade=0.005)
        self.add_universe(self.universe.etf(self.spy, self.universe_settings, self._members))
        self.schedule.on(self.date_rules.every_day(self.spy), self.time_rules.at(8, 0), self.trade)

    def _members(self, constituents):
        ranked = sorted((c for c in constituents if c.weight), key=lambda c: c.weight, reverse=True)
        self.big = [c.symbol for c in ranked[:100]]
        return []

    # ------------------------------------------------------------ one decision every morning, on finished closes only
    def trade(self):
        if len(self.big) < 40:
            return
        new_month = self.time.month != self.month
        self.month = self.time.month
        if new_month:
            named = {sid(s): s for s in self.big}
            self.known.update(named)
            keep = set(named) | self.sleeves.held() | {"SPY"}
            self.stocks.drop([n for n in self.stocks.named if n not in keep])
            self.stocks.add(named)
            self.members = list(named)
        self.etfs.update(); self.vix.update(); self.stocks.update()
        self.stocks.trim(300)

        px = self.etfs.frame()
        px = px[px["SPY"].notna()].iloc[-1000:].reindex(columns=ETFS)
        cash = pd.Series([self.risk_free_interest_rate_model.get_interest_rate(d.to_pydatetime()) / 252 for d in px.index], px.index)
        weights = build(px, self.vix.frame()["VIX"].reindex(px.index).ffill(), cash)
        today = {k: w.iloc[-1].to_dict() for k, w in weights.items()}
        table = self.stocks.frame()
        today.update(self.sleeves.step(table, [n for n in self.members if n in table.columns], new_month, float(cash.iloc[-1])))

        value = float(self.portfolio.total_portfolio_value)
        self.peak = max(self.peak, value)
        if new_month or not self.alloc:
            R = sleeve_returns(weights, px, cash)
            for k in NAMES:
                R[k] = pd.Series(self.sleeves.returns[k], dtype=float).reindex(R.index)
            E = estimates(R.iloc[-756:], px["SPY"].pct_change() - cash)
            if E is None:
                return
            w, hit = risk_gate(allocate(E, self.rule), E, 1 - value / self.peak)
            new = dict(zip(E["el"], w))
            moved = sum(abs(new.get(k, 0) - self.alloc.get(k, 0)) for k in set(new) | set(self.alloc))
            if moved > self.band * max(sum(self.alloc.values()), 1e-9) or set(new) != set(self.alloc):
                self.alloc = new
            self.log(" | ".join(f"{k} {x:.2f}" for k, x in sorted(self.alloc.items(), key=lambda t: -t[1])) + f" | limits {hit}")
            for k, x in list(self.alloc.items())[:9]:                    # free accounts can plot ten series
                self.plot("Allocation", k, x)

        self.count += 1
        if not new_month and self.count % self.trade_every:              # the virtual books above are still updated every day
            return
        # net the twelve books into one order list: offsetting positions never reach the market
        target = defaultdict(float)
        for k, a in self.alloc.items():
            for n, x in today.get(k, {}).items():
                target[n] += a * x
        gross = sum(abs(x) for x in target.values())
        scale = min(1.0, self.max_gross_assets / gross) if gross > 0 else 0.0
        orders = {}
        for n, x in target.items():
            symbol = self.symbols.get(n) or self.known.get(n)
            if symbol is None:
                continue
            if not self.securities.contains_key(symbol):
                self.add_security(symbol, Resolution.DAILY)
            orders[symbol] = scale * x
        self.executor.rebalance(orders, "portfolio")
        if new_month:
            self.plot("Risk", "Gross exposure", scale * gross)
            self.plot("Risk", "Drawdown %", 100 * (1 - value / self.peak))
