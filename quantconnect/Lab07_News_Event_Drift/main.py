# LAB 07 - Drift after news-like events, market-hedged, 20-day holding period
# Source notebook: News_Trading_ML_Agentic_Claude.ipynb. Headlines are replaced by free footprints of news (see README).
from AlgorithmImports import *
import numpy as np
import pandas as pd
from event_panel import EventPanel
from drift_model import DriftModel, catalyst
from qc_toolkit import Executor, daily_history, sid


class NewsEventDrift(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2016, 1, 4)
        self.set_end_date(2021, 12, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.universe_settings.resolution = Resolution.DAILY
        self.n_stocks = self.get_parameter("n_stocks", 500)
        self.hold = self.get_parameter("hold_days", 20)                 # the horizon the notebook froze before its test
        self.min_shock = self.get_parameter("min_shock", 2.5)           # size of the move in standard deviations
        self.use_cells = self.get_parameter("use_cells", 0) == 1        # 1 = average with the catalyst table
        self.per_day = self.get_parameter("max_new_per_day", 3)         # keeps the order count inside the budget
        self.vol_target, self.max_gross, self.name_cap, self.min_train = 0.10, 2.0, 0.03, 800

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.add_universe(self.date_rules.month_start(self.spy), self._select)
        self.panel, self.model = EventPanel(), DriftModel()
        self.symbols, self.fresh = {}, set()
        self.pending, self.finished = [], []                            # events waiting for, or holding, their outcome
        self.positions = {}
        self.executor = Executor(self)
        self.train(self.date_rules.month_start(self.spy), self.time_rules.at(6, 0), self.refit)
        self.schedule.on(self.date_rules.every_day(self.spy), self.time_rules.at(8, 0), self.trade)

    # ------------------------------------------------------------ data
    def _select(self, fundamental):
        ok = [f for f in fundamental if f.has_fundamental_data and f.price > 5 and f.dollar_volume > 1e7]
        top = sorted(ok, key=lambda f: f.dollar_volume, reverse=True)[:self.n_stocks]
        return [f.symbol for f in top] + [p["symbol"] for p in self.positions.values()]

    def on_securities_changed(self, changes):
        for s in changes.added_securities:
            if s.symbol != self.spy:
                self.symbols[sid(s.symbol)] = s.symbol
                self.fresh.add(sid(s.symbol))

    def on_data(self, data):
        """Store the bars that have just closed."""
        if not data.bars.contains_key(self.spy):
            return
        close, dollar = {}, {}
        for symbol, bar in data.bars.items():
            if symbol != self.spy and float(bar.close) > 0:
                k = sid(symbol)
                close[k], dollar[k] = float(bar.close), float(bar.close) * float(bar.volume)
        if len(close) > 20:
            self.panel.append(pd.Timestamp(self.time).normalize(), close, dollar)

    # ------------------------------------------------------------ learning
    def refit(self):
        """Every quarter, on events whose 20-day outcome is complete."""
        if self.time.month not in (1, 4, 7, 10) and self.model.ready:
            return
        if len(self.finished) >= self.min_train:
            self.model.fit(pd.DataFrame(self.finished[-12000:]), self.use_cells)
            self.log(f"drift model refit on {min(len(self.finished), 12000)} finished events")

    # ------------------------------------------------------------ the morning routine
    def trade(self):
        if self.executor.halted:
            return
        if self.fresh:
            names = [n for n in self.fresh if n not in self.panel.close.columns]
            self.fresh = set()
            got = daily_history(self, [self.symbols[n] for n in names], self.time - timedelta(days=190), fields=("close", "volume")) if names else {}
            if got and not got["close"].empty:
                self.panel.merge(got["close"], got["close"] * got["volume"])
        if len(self.panel.close) < 70:
            return
        self.panel.compute()
        self._score_old_events()
        events = self.panel.events(self.min_shock)
        if len(events):
            events = self._add_catalyst(events)
            self.pending += events.reset_index(names="name").to_dict("records")
        self._close_expired()
        if self.model.ready and len(events):
            self._open_new(events)
        self._hedge()

    def _add_catalyst(self, events):
        ages = {}
        for f in self.fundamentals([self.symbols[n] for n in events.index]):
            filed = f.earning_reports.file_date.three_months if f is not None and f.has_fundamental_data else None
            ages[sid(f.symbol)] = (events["day"].iloc[0] - pd.Timestamp(filed)).days if filed is not None and filed.year > 1990 else 999
        events["cat"] = [catalyst(a, ages.get(n, 999)) for n, a in events["avol"].items()]
        return events

    def _score_old_events(self):
        waiting = []
        for e in self.pending:
            d = self.panel.drift(e["name"], e["entry"], self.hold)
            if d is None:
                waiting.append(e)
            elif np.isfinite(d):
                self.finished.append({**e, "z": float(np.clip(d / (e["vol"] * np.sqrt(self.hold)), -3, 3))})
        self.pending = waiting

    def _close_expired(self):
        for n, p in list(self.positions.items()):
            p["age"] += 1
            if p["age"] >= self.hold:
                self.executor.send(p["symbol"], -self.portfolio[p["symbol"]].quantity, "20 days over")
                del self.positions[n]

    def _open_new(self, events):
        score = self.model.predict(events)
        lever = self._leverage()
        equity = float(self.portfolio.total_portfolio_value)
        gross = sum(abs(p["weight"]) for p in self.positions.values())
        order = score.abs().sort_values(ascending=False).index
        opened = 0
        for n in order:
            symbol = self.symbols.get(n)
            if opened >= self.per_day or abs(score[n]) < 0.5:
                break
            if n in self.positions or symbol is None or not self.securities.contains_key(symbol) or self.portfolio[symbol].invested:
                continue
            unit = float(score[n] * .01 * np.clip(.03 / events.at[n, "vol"], .2, 3))      # inverse-volatility size
            w = float(np.clip(unit * lever, -self.name_cap, self.name_cap))
            price = float(self.securities[symbol].price)
            if price <= 0 or gross + abs(w) > self.max_gross:
                continue
            if self.executor.send(symbol, w * equity / price, f"{events.at[n, 'cat']} {score[n]:+.1f}") is not None:
                self.positions[n] = dict(symbol=symbol, weight=w, unit=unit, age=0)
                gross += abs(w)
                opened += 1

    def _leverage(self):
        """Volatility target divided by the risk of the unlevered book over the last 60 days."""
        held = [n for n in self.positions if n in self.panel.abn.columns]
        if len(held) < 10:
            return 2.0
        w = np.array([self.positions[n]["unit"] for n in held])
        sd = (self.panel.abn[held].iloc[-60:].fillna(0).values @ w).std() * np.sqrt(252)
        return float(np.clip(self.vol_target / max(sd, 1e-4), 0.5, 4.0))

    def _hedge(self):
        """Short SPY against the net position of the stock book; adjusted only when it is 3% of equity off."""
        equity = float(self.portfolio.total_portfolio_value)
        net = sum(float(self.portfolio[p["symbol"]].holdings_value) for p in self.positions.values()) / equity
        now = float(self.portfolio[self.spy].holdings_value) / equity
        if abs(-net - now) > 0.03:
            self.executor.send(self.spy, (-net - now) * equity / float(self.securities[self.spy].price), "market hedge")
        self.plot("Book", "Positions", len(self.positions))
        self.plot("Book", "Net stock exposure %", 100 * net)
