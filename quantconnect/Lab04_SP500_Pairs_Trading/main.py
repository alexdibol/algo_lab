# LAB 04 - Walk-forward pairs trading inside the S&P 500 (cointegration baseline, distance as an option)
# Source notebook: SP500_Pairs_Trading_Benchmark.ipynb. Data: SPY constituents, Morningstar sectors, daily equity bars.
from AlgorithmImports import *
import hashlib
from collections import defaultdict
from pair_math import candidate_pairs, select
from pair_trade import PairTrade
from qc_toolkit import Executor, daily_history, sid


class SP500PairsTrading(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2011, 1, 3)
        self.set_end_date(2025, 12, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.universe_settings.resolution = Resolution.DAILY
        self.method = self.get_parameter("method", "coint")            # coint | distance | correlation
        self.n_stocks = self.get_parameter("n_stocks", 200)            # fixed random draw from the index on each date
        self.n_pairs = self.get_parameter("n_pairs", 20)
        self.form_days, self.trade_days = 252, 126
        self.leverage = self.get_parameter("gross", 1.0)               # gross exposure when all pair slots are open

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.members, self.pairs, self.age = [], [], 10 ** 6
        self.known, self.active, self.last_target = {}, {}, {}         # sid -> Symbol; sid -> weight
        self.executor = Executor(self, min_trade=0.0005)
        self.add_universe(self.universe.etf(self.spy, self.universe_settings, self._members))
        self.schedule.on(self.date_rules.every_day(self.spy), self.time_rules.at(8, 0), self.trade)

    def _members(self, constituents):
        """Point-in-time index membership. Nothing is subscribed here; only selected pairs are."""
        self.members = [c.symbol for c in constituents]
        return []

    # ------------------------------------------------------------ every six months: new formation window
    def form(self):
        draw = sorted(self.members, key=lambda s: hashlib.md5(f"pairs-2026|{sid(s)}".encode()).hexdigest())[:self.n_stocks]
        if len(draw) < 20:
            return False
        sectors, self.lookup = {}, {sid(s): s for s in draw}
        for f in self.fundamentals(draw):
            code = f.asset_classification.morningstar_sector_code if f is not None and f.has_fundamental_data else 0
            if code:
                sectors[sid(f.symbol)] = int(code)
        px = daily_history(self, draw, self.time - timedelta(days=375))["close"].tail(self.form_days)
        cands = candidate_pairs(px, sectors)
        chosen = select(cands, self.method, self.n_pairs)
        kind = "coint" if self.method == "coint" else "distance"
        self.pairs = [PairTrade(r, kind) for _, r in chosen.iterrows()]
        new = {n for p in self.pairs for n in (p.a, p.b)}
        for n in new:
            self.add_security(self.lookup[n], Resolution.DAILY)
        self.active = {n: self.lookup[n] for n in new}
        self.known.update(self.active)
        self.log(f"{len(px.columns)} stocks, {len(cands)} pairs tested, {len(self.pairs)} selected")
        return True

    # ------------------------------------------------------------ every morning, on yesterday's closes
    def trade(self):
        self.age += 1
        if self.age >= self.trade_days:
            if not self.form():
                return
            self.age = 0
        if not self.pairs:
            return
        close = daily_history(self, list(self.active.values()), self.time - timedelta(days=6))["close"]
        if close.empty:
            return
        last = close.ffill(limit=2).iloc[-1]
        target, open_pairs = defaultdict(float), 0
        final_day = self.age == self.trade_days - 1                    # flat at the end of the trading window
        for p in self.pairs:
            before = p.pos
            pos = 0 if final_day else p.step(float(last.get(p.a, float("nan"))), float(last.get(p.b, float("nan"))))
            open_pairs += pos != 0
            if pos != before:
                p.entry_weights = tuple(pos * w * self.leverage / self.n_pairs for w in p.weights())
            if pos != 0:
                target[p.a] += p.entry_weights[0]
                target[p.b] += p.entry_weights[1]
        # Only names whose target changed are traded, so prices can drift between entry and exit
        previous, self.last_target = self.last_target, dict(target)
        changed = {n for n in set(previous) | set(target) if abs(previous.get(n, 0) - target.get(n, 0)) > 1e-9}
        orders = {self.known[n]: target.get(n, 0.0) for n in changed}
        self.executor.rebalance(orders, "pairs", close_missing=False)
        self.plot("Pairs", "Open pairs", open_pairs)

    def on_securities_changed(self, changes):
        for s in changes.removed_securities:                           # delisted or dropped names must not linger
            if s.invested:
                self.liquidate(s.symbol, tag="removed")
