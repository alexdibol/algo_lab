# LAB 12 - Long-short equity: five-style composite, neutral to beta, size and sector, rebalanced monthly
# Source notebook: Lab_12_Long_Short_Equity.ipynb. Data: SPY constituents, Morningstar statements, daily equity bars.
from AlgorithmImports import *
import numpy as np
import pandas as pd
from factor_scores import accounting, composite, neutral_weights, price_characteristics
from qc_toolkit import Executor, PriceStore, sid


class LongShortFactors(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2015, 1, 2)
        self.set_end_date(2025, 12, 31)
        self.set_cash(2_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.universe_settings.resolution = Resolution.DAILY
        self.score_name = self.get_parameter("score", "five_style")     # five_style | price | momentum | value | quality | defensive ...
        self.n_side = self.get_parameter("names_per_side", 30)
        self.speed = self.get_parameter("speed", 0.5)                   # move half-way to the new book each month (notebook, cell 7)
        self.leg = self.get_parameter("leg_exposure", 0.90)             # long and short exposure as a share of equity

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.members, self.weights = [], pd.Series(dtype=float)
        self.store = PriceStore(self, {"SPY": self.spy}, datetime(2009, 11, 2))
        self.known = {}
        self.executor = Executor(self, max_orders=9400, min_trade=0.005)
        self.add_universe(self.universe.etf(self.spy, self.universe_settings, self._members))
        self.schedule.on(self.date_rules.month_start(self.spy), self.time_rules.at(8, 0), self.rebalance)

    def _members(self, constituents):
        self.members = [c.symbol for c in constituents]
        return []

    def rebalance(self):
        if len(self.members) < 50:
            return
        named = {sid(s): s for s in self.members}
        self.known.update(named)
        gone = [n for n in self.store.named if n not in named and n != "SPY" and n not in self.weights.index]
        self.store.drop(gone)
        self.store.add(named)                                           # five years of history for new members only
        self.store.update()
        self.store.trim(1320)
        px = self.store.frame()
        chars = price_characteristics(px[[n for n in named if n in px.columns]], px["SPY"])
        books = {sid(f.symbol): accounting(f) for f in self.fundamentals([named[n] for n in chars.index]) if f is not None and f.has_fundamental_data}
        table = chars.join(pd.DataFrame(books).T.astype(float), how="inner")
        table = table[table["sector"] > 0].replace([np.inf, -np.inf], np.nan)
        if len(table) < 50:
            return
        w = neutral_weights(composite(table, self.score_name), table, self.n_side, cap=1.6 / self.n_side)
        if len(self.weights):
            names = self.weights.index.union(w.index)
            w = (1 - self.speed) * self.weights.reindex(names).fillna(0) + self.speed * w.reindex(names).fillna(0)
            w = w[w.index.isin(table.index) & (w.abs() > 0.004)]         # leave the index, or fade out, and the position closes
        w = w * 2 / w.abs().sum()
        w = w - w.mean()                                                 # dollar-neutral after the small names are dropped
        self.weights = w
        for n in w.index:
            self.add_security(self.known[n], Resolution.DAILY)
        self.executor.rebalance({self.known[n]: self.leg * x for n, x in w.items()}, self.score_name)
        t = table.loc[w.index]
        self.plot("Neutrality", "Estimated beta", float((w * t["beta"]).sum()))
        self.plot("Neutrality", "Net dollars", float(w.sum()))
        self.plot("Book", "Names", len(w))
        self.log(f"{len(table)} companies ranked, {len(w)} held, beta {(w * t['beta']).sum():+.3f}")
