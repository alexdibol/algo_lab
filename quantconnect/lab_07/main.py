# ==============================================================================
# ALGO TRADING LABS
# Laboratory 07: News-event drift
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: News_Trading_ML_Agentic_Claude.ipynb
# Strategy: after a large abnormal move, forecast the 20-day drift with gradient boosting and hold the strongest signals, market-hedged
# Data: 500 most traded US stocks, Morningstar filing dates, SPY; daily bars
# Libraries: listed in section F
# Approximation: NO NEWS IS READ: an event is a move above 3% and 2.5 standard deviations
# Approximation: the text model is not included; the model the notebook froze needs no text and is kept
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab07EventDrift(QCAlgorithm):

    def initialize(self):
        self.report = LabReport(self)  # the first message says which file is running
        versions = _load_scientific_libraries()
        self.set_start_date(*BACKTEST_START)
        self.set_end_date(*BACKTEST_END)
        self.set_cash(INITIAL_CAPITAL)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.universe_settings.resolution = Resolution.DAILY
        self.n_stocks = self.get_parameter("n_stocks", N_STOCKS)
        self.hold = self.get_parameter("hold_days", HOLD_DAYS)
        self.min_shock = self.get_parameter("min_shock", MIN_SHOCK)
        self.use_cells = self.get_parameter("use_cells", USE_CELLS) == 1
        self.per_day = self.get_parameter("max_new_per_day", MAX_NEW_PER_DAY)
        self.vol_target, self.max_gross, self.name_cap, self.min_train = VOL_TARGET, MAX_GROSS, NAME_CAP, MIN_EVENTS

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.add_universe(self.date_rules.month_start(self.spy), self._select)
        self.panel, self.model = EventPanel(), DriftModel()
        self.symbols, self.fresh = {}, set()
        self.pending, self.finished = [], []  # events waiting for, or holding, their outcome
        self.positions = {}
        self.executor = Executor(self, self.report)
        self.train(self.date_rules.month_start(self.spy), self.time_rules.at(6, 0), self.refit)
        self.schedule.on(self.date_rules.every_day(self.spy), self.time_rules.at(8, 0), self.trade)
        self.report.ready(self.spy, versions)

    # --- data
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

    # --- learning
    def refit(self):
        """Every quarter, on events whose 20-day outcome is complete."""
        if self.time.month not in (1, 4, 7, 10) and self.model.ready:
            return
        if len(self.finished) >= self.min_train:
            self.model.fit(pd.DataFrame(self.finished), self.use_cells)
            self.report.count("model fits")
            self.report.note(f"drift model refit on {len(self.finished)} finished events")

    # --- the morning routine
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
            self.report.count("events", len(events))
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
        self.pending, self.finished = waiting, self.finished[-MAX_EVENTS:]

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
            unit = float(score[n] * .01 * np.clip(.03 / events.at[n, "vol"], .2, 3))  # inverse-volatility size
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

    def on_order_event(self, event):
        self.report.on_order(event)

    def on_end_of_algorithm(self):
        self.report.finish()


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 07",
       "name": "News-event drift",
       "version": "V2.0",
       "trading": "daily, at most 3 new positions",
       "training": "quarterly",
       "window": "last 12,000 finished events",
       "universe": "500 most traded stocks",
       "data": "daily bars, filing dates"}
BACKTEST_START = (2016, 1, 4)
BACKTEST_END = (2021, 12, 31)
INITIAL_CAPITAL = 1_000_000
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
N_STOCKS = 500
HOLD_DAYS = 20  # the horizon the notebook froze before its test
MIN_SHOCK = 2.5  # size of the move in standard deviations
USE_CELLS = 0  # 1 = average with the catalyst table
MAX_NEW_PER_DAY = 3  # keeps the order count inside the budget
# Fixed settings
MAX_EVENTS, MIN_EVENTS = 12_000, 800  # training window; events needed before the first trade
VOL_TARGET, MAX_GROSS, NAME_CAP = 0.10, 2.0, 0.03


# ---- F  DEFERRED SCIENTIFIC LIBRARIES


def _load_scientific_libraries():
    """Import inside initialize() and name the library that fails. Returns the versions for the log."""
    global np, pd, HistGradientBoostingRegressor
    step = ""
    try:
        step = "NumPy"
        import numpy as np
        step = "Pandas"
        import pandas as pd
        step = "scikit-learn"
        from sklearn.ensemble import HistGradientBoostingRegressor
    except Exception as exc:
        raise RuntimeError(f"{step} dependency failed: {exc}") from exc
    import importlib
    return [f"{m} {importlib.import_module(m).__version__}" for m in ("numpy", "pandas", "sklearn")]


# ---- G  PRICE PANEL AND EVENTS
# Rolling table of closes and dollar volumes, abnormal returns, and the detector of news-like events.
KEEP = 130
MIN_PRICE, MIN_ADV, MIN_MOVE = 5.0, 3e6, 0.03


class EventPanel:
    def __init__(self):
        self.close, self.dollar = pd.DataFrame(), pd.DataFrame()

    def merge(self, close, dollar):
        """Add the look-back of names that have just joined the universe."""
        new = [c for c in close.columns if c not in self.close.columns]
        if new:
            self.close = pd.concat([self.close, close[new]], axis=1).sort_index().iloc[-KEEP:]
            self.dollar = pd.concat([self.dollar, dollar[new]], axis=1).sort_index().iloc[-KEEP:]

    def append(self, day, close, dollar):
        if len(self.close) and day <= self.close.index[-1]:
            return False
        self.close = pd.concat([self.close, pd.DataFrame([close], index=[day])]).iloc[-KEEP:]
        self.dollar = pd.concat([self.dollar, pd.DataFrame([dollar], index=[day])]).iloc[-KEEP:]
        if len(self.close) % 25 == 0:  # forget names that stopped trading
            live = self.close.columns[self.close.iloc[-30:].notna().any()]
            self.close, self.dollar = self.close[live], self.dollar[live]
        return True

    def compute(self):
        c = self.close
        r = c.pct_change(fill_method=None)
        r = r.mask((r > 3) | (r < -0.95))
        self.adv = self.dollar.rolling(20, min_periods=10).median().shift(1)
        liquid = (c.shift(1) > MIN_PRICE) & (self.adv > MIN_ADV)
        self.market = r.where(liquid).clip(-.5, .5).mean(axis=1).fillna(0)  # equal-weighted liquid stocks
        self.abn = r.sub(self.market, axis=0)
        self.vol = self.abn.clip(-.3, .3).rolling(60, min_periods=20).std().shift(1)
        self.cum = self.abn.fillna(0).cumsum()
        self.liquid = liquid

    def events(self, min_shock):
        """Events of the day BEFORE the last one: the reaction of the following session is then known too."""
        if len(self.close) < 70:
            return pd.DataFrame()
        i = -2
        day, last = self.close.index[i], self.close.index[-1]
        move, vol, adv = self.abn.iloc[i], self.vol.iloc[i], self.adv.iloc[i]
        shock = (move / vol).clip(-15, 15)
        ok = self.liquid.iloc[i] & (move.abs() > MIN_MOVE) & (shock.abs() >= min_shock) & self.close.iloc[-1].notna()
        names = ok.index[ok.fillna(False).astype(bool)]
        if len(names) == 0:
            return pd.DataFrame()
        cum = self.cum
        e = pd.DataFrame({"move": move[names], "shock": shock[names], "vol": vol[names],
                          "mom20": (cum.iloc[i - 1] - cum.iloc[i - 21])[names], "mom5": (cum.iloc[i - 1] - cum.iloc[i - 6])[names],
                          "next1": self.abn.iloc[-1][names].fillna(0),
                          "avol": np.log((self.dollar.iloc[i] / adv)[names].clip(.05, 200)), "ladv": np.log(adv[names])})
        e["day"], e["entry"] = day, last
        return e.dropna()

    def drift(self, name, entry, horizon):
        """Abnormal return from the entry close to 'horizon' sessions later; None while it is still running."""
        if entry not in self.cum.index:
            return np.nan
        i = self.cum.index.get_loc(entry)
        if i + horizon >= len(self.cum):
            return None
        return float(self.cum[name].iloc[i + horizon] - self.cum[name].iloc[i]) if name in self.cum.columns else np.nan


# ---- H  DRIFT MODEL
# Two learners from the notebook that need no text: event cells with shrinkage, and shallow gradient boosting.
NUM = ["move", "shock", "vol", "mom20", "mom5", "next1", "avol", "ladv"]


def catalyst(row_avol, days_since_filing):
    """Stand-in for the headline: did the move come with a stated reason?"""
    if 0 <= days_since_filing <= 5:
        return "company report"
    return "heavy volume" if row_avol > np.log(3) else "no visible reason"


class DriftModel:
    ready = False

    def fit(self, ev, use_cells):
        """ev: finished events with their outcome z (drift / expected volatility)."""
        self.use_cells = use_cells
        z = ev["z"].clip(-3, 3)
        self.tree = HistGradientBoostingRegressor(max_iter=120, learning_rate=.03, max_leaf_nodes=8, min_samples_leaf=100,
                                                  l2_regularization=10, early_stopping=False, random_state=0).fit(ev[NUM], z)
        self.sd_tree = np.std(self.tree.predict(ev[NUM])) + 1e-9
        # empirical Bayes: noisy cells are pulled towards the average of their direction
        d = ev.assign(z=z, up=ev["move"] > 0)
        self.base = d.groupby("up")["z"].mean().to_dict()
        g = d.groupby(["cat", "up"])["z"].agg(["mean", "var", "size"])
        prior = np.array([self.base[u] for _, u in g.index])
        se2 = (g["var"] / g["size"]).fillna(1).values
        tau2 = max(np.average((g["mean"].values - prior) ** 2 - se2, weights=g["size"].values), 1e-4)
        self.cells = dict(zip(g.index, prior + tau2 / (tau2 + se2) * (g["mean"].values - prior)))
        self.sd_cell = np.std([self.cells[c, u] for c, u in zip(d["cat"], d["up"])]) + 1e-9
        self.ready = True

    def predict(self, ev):
        s = self.tree.predict(ev[NUM]) / self.sd_tree
        if self.use_cells:
            c = np.array([self.cells.get((k, m > 0), self.base.get(m > 0, 0.0)) for k, m in zip(ev["cat"], ev["move"])]) / self.sd_cell
            s = (s + c) / 2
        return pd.Series(np.clip(s, -2, 2), ev.index)


# ---- K  EXECUTION


def sid(symbol):
    """Stable text key of a Symbol."""
    return str(symbol.id)


def daily_history(algo, symbols, start, fields=("close",), mode=None):
    """{field: table of days x sid} of finished daily bars from start until now."""
    kw = {} if mode is None else {"data_normalization_mode": mode}
    parts, symbols = {f: [] for f in fields}, list(symbols)
    for i in range(0, len(symbols), 100):
        df = algo.history(symbols[i:i + 100], start, algo.time, Resolution.DAILY, **kw)
        for f in fields:
            if df is None or len(df) == 0 or f not in df.columns:
                continue
            wide = df[f].unstack(level=0)
            wide.columns = [sid(c) if hasattr(c, "id") else str(c) for c in wide.columns]
            wide.index = pd.DatetimeIndex(wide.index).normalize()
            parts[f].append(wide.groupby(level=0).last())
    return {f: pd.concat(p, axis=1).sort_index() if p else pd.DataFrame() for f, p in parts.items()}


class Executor:
    """Turns weights into Market-On-Open orders and keeps the backtest inside its order budget."""

    def __init__(self, algo, report):
        self.algo, self.report, self.stopped, self.tickets = algo, report, False, []

    @property
    def halted(self):
        return self._over_budget(0)

    def _over_budget(self, planned):
        """Close the WHOLE book once when the budget is used up, so that no hedge is left alone."""
        algo = self.algo
        if not self.stopped and not algo.live_mode and algo.transactions.orders_count + planned >= MAX_ORDERS:
            self.stopped = True
            self.report.halt("ORDER BUDGET EXHAUSTED: book closed, trading stopped. Shorten the backtest window.")
            algo.liquidate(tag="order budget")
        return self.stopped

    def send(self, symbol, quantity, tag=""):
        quantity = int(quantity)
        if quantity == 0 or self.stopped:
            return None
        today, waiting = self.algo.time.date(), []
        for day, t in self.tickets:  # an old unfilled order must not add to a new one
            if t.status not in (OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.INVALID):
                if day < today:
                    t.cancel("not filled at the open")
                    self.report.count("stale orders canceled")
                else:
                    waiting.append((day, t))
        ticket = self.algo.market_on_open_order(symbol, quantity, tag=tag)
        self.tickets = waiting + [(today, ticket)]
        return ticket


# ---- L  DIAGNOSTICS


class LabReport:
    """Says which file is running, on which dates, and how the run ended. Routine notes stop early, so the heartbeats
    and the final report always fit in the 10 KB of logs that a free account keeps."""

    def __init__(self, algo):
        self.algo, self.used, self.skipped, self.rejected, self.counts = algo, 0, 0, 0, {}
        self.year = self.first = self.last = self.halted = self.start = None
        algo.debug(f"{LAB['id']} {LAB['version']}: algorithm class loaded")

    def say(self, text, reserve=0):
        size = len(text) + 21  # LEAN adds a time stamp
        if self.used + size > LOG_LIMIT - reserve:
            self.skipped += 1
        else:
            self.used += size
            self.algo.log(text)

    def note(self, text):
        self.say(text, 3600)

    def count(self, name, k=1):
        self.counts[name] = self.counts.get(name, 0) + k

    def halt(self, text):
        self.halted = self.algo.time
        self.say(f"{self.halted.date()} {text}")

    def ready(self, symbol, versions):
        self.say(" | ".join(f"{k.upper()} {v}" for k, v in LAB.items()))
        self.say(f"REQUESTED {BACKTEST_START} to {BACKTEST_END} | CAPITAL {INITIAL_CAPITAL:,} | ORDER BUDGET {MAX_ORDERS}")
        self.say("DEPENDENCIES OK: " + ", ".join(versions))
        self.algo.schedule.on(self.algo.date_rules.every_day(symbol), self.algo.time_rules.at(7, 0), self.heartbeat)
        self.say("INITIALIZATION COMPLETE")

    def heartbeat(self):
        a, value = self.algo, float(self.algo.portfolio.total_portfolio_value)
        if self.start is None:
            self.start = a.time
            ok = 0 <= (a.time - datetime(*BACKTEST_START)).days <= 7 and abs(value / INITIAL_CAPITAL - 1) < 0.01
            self.say(f"FIRST SESSION {a.time.date()} | capital {value:,.0f} | {'as requested' if ok else 'NOT AS REQUESTED'}")
        if a.time.year != self.year:
            self.year, held = a.time.year, sum(1 for h in a.portfolio.values() if h.invested)
            self.say(f"HEARTBEAT {a.time.date()} | value {value:,.0f} | orders {a.transactions.orders_count} | positions {held}"
                     + (" | HALTED" if self.halted else ""))

    def on_order(self, event):
        if event.status == OrderStatus.FILLED:
            self.last = self.algo.time
            self.first = self.first or self.last
        elif event.status == OrderStatus.INVALID:
            self.rejected += 1
            if self.rejected <= 3:
                self.say(f"ORDER REJECTED {event.symbol.value}: {str(event.message)[:120]}")

    def finish(self, *lines):
        a, end = self.algo, datetime(*BACKTEST_END)
        status = ("ENDED EARLY" if (end - a.time).days > 5 else "ORDER BUDGET EXHAUSTED" if self.halted
                  else "NO TRADES: check data and counts" if self.last is None
                  else "STOPPED TRADING LONG BEFORE THE END" if (a.time - self.last).days > 400 else "COMPLETED")
        day = lambda t: t.date() if t else "none"
        self.say(f"FINAL STATUS: {status}")
        self.say(f"FINAL DATE {a.time.date()} | requested {end.date()} | trades from {day(self.first)} to {day(self.last)} | halted {day(self.halted)}")
        self.say(f"ORDERS {a.transactions.orders_count} of {MAX_ORDERS} | rejected {self.rejected} | "
                 + " | ".join(f"{k} {v}" for k, v in self.counts.items()))
        for text in lines:
            self.say(text)
        self.say(f"FINAL PORTFOLIO VALUE {float(a.portfolio.total_portfolio_value):,.2f} | notes left out {self.skipped}")
