# LAB 06 - Fundamentals: buy strong, improving, disciplined companies at a sensible price, rebalanced quarterly
# Source notebook: fundamentals_sp500_haiku.ipynb. Data: SPY constituents, Morningstar statements, daily equity bars.
from AlgorithmImports import *
import hashlib
import pandas as pd
from scoring import snapshot, ratios, score, choose
from qc_toolkit import Executor, sid


class FundamentalQualityValue(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2014, 1, 2)                                # first year only collects the year-ago statements
        self.set_end_date(2025, 12, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.universe_settings.resolution = Resolution.DAILY
        self.strategy = self.get_parameter("strategy", "fundamentals")  # fundamentals | strongest | quality | value | improvement | discipline
        self.n_universe = self.get_parameter("n_universe", 200)         # companies drawn by lottery from the index
        self.n_hold = self.get_parameter("n_hold", 40)
        self.sell_rank = self.get_parameter("sell_rank", 60)

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.members, self.archive, self.book = [], [], {}
        self.executor = Executor(self, min_trade=0.001)
        self.add_universe(self.universe.etf(self.spy, self.universe_settings, self._members))
        # signals use the last close of February, May, August and November; orders fill at the next open
        self.schedule.on(self.date_rules.month_start(self.spy), self.time_rules.at(8, 0), self.rebalance)

    def _members(self, constituents):
        self.members = [c.symbol for c in constituents]                 # membership as it was on this day
        return []

    def rebalance(self):
        if self.time.month not in (3, 6, 9, 12) or not self.members:
            return
        by_sid = {sid(s): s for s in self.members}
        now, caps = {}, {}
        for f in self.fundamentals(self.members):
            if f is not None and f.has_fundamental_data:
                now[sid(f.symbol)] = snapshot(f)
        year_ago = self.archive[-4] if len(self.archive) >= 4 else None
        self.archive = (self.archive + [now])[-5:]
        if year_ago is None:
            return
        # the same lottery number for a company on every date keeps the sample stable without looking ahead
        draw = sorted((n for n in now if now[n]["sector"]), key=lambda n: hashlib.md5(f"fundamentals-2026|{n}".encode()).hexdigest())
        sample = draw[:self.n_universe]
        table = pd.DataFrame({n: ratios(now[n], year_ago.get(n)) for n in sample}).T.astype(float)
        ranked = score(table, self.strategy)
        held = {n for n, s in self.book.items() if self.portfolio[s].invested}
        chosen = choose(ranked, held, self.n_hold, self.sell_rank)
        for n in chosen:
            self.add_security(by_sid[n], Resolution.DAILY)
        self.book = {n: by_sid[n] for n in chosen}
        self.executor.rebalance({s: 0.98 / self.n_hold for s in self.book.values()}, self.strategy)
        self.plot("Selection", "Companies ranked", len(ranked))
        self.plot("Selection", "Kept from last quarter", len(held & set(chosen)))
        self.log(f"ranked {len(ranked)}, new names {len(set(chosen) - held)}")
