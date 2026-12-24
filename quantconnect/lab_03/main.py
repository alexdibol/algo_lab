# ==============================================================================
# ALGO TRADING LABS
# Laboratory 03: Fibonacci retracements
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: Fibonacci_Retracements_Study.ipynb
# Strategy: limit orders at the 38.2, 50 and 61.8% retracements of confirmed swings; target and stop 1 ATR away
# Data: hourly and daily bars of 12 US-listed ETFs
# Libraries: listed in section F
# Approximation: ETFs stand in for foreign indices, futures, FX and crypto
# Approximation: stops are checked on hourly bars, so a fast move can fill beyond 1 ATR
# Approximation: the machine-learning filter is not included
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab03Fibonacci(QCAlgorithm):

    def initialize(self):
        self.report = LabReport(self)  # the first message says which file is running
        versions = _load_scientific_libraries()
        self.set_start_date(*BACKTEST_START)
        self.set_end_date(*BACKTEST_END)
        self.set_cash(INITIAL_CAPITAL)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        # Run the same backtest with level_set = placebo_low / placebo_high: a real Fibonacci effect must beat both
        self.ratios = LEVEL_SETS[self.get_parameter("level_set", LEVEL_SET)]
        self.swing_k = self.get_parameter("swing_atr", SWING_ATR)
        self.risk = self.get_parameter("risk_per_trade", RISK_PER_TRADE)
        self.horizon, self.max_gross = HOLD_SESSIONS, MAX_GROSS
        self.executor = Executor(self, self.report)

        self.symbols = {t: self.add_equity(t, Resolution.HOUR).symbol for t in UNIVERSE}
        self.set_benchmark(self.symbols["SPY"])
        self.store = PriceStore(self, self.symbols, datetime(*HISTORY_START), ("open", "high", "low", "close"))
        self.trackers = {(t, d): SwingTracker(d, self.swing_k, self.ratios) for t in UNIVERSE for d in (1, -1)}
        self.fed = {}  # last bar given to each tracker
        self.entries, self.trades, self.exits = {}, {}, {}  # resting entries, open trades, target order ids
        self.wins = self.losses = 0
        self.schedule.on(self.date_rules.every_day(self.symbols["SPY"]), self.time_rules.at(8, 0), self.plan)
        self.report.ready(self.symbols["SPY"], versions)

    # --- every morning: refresh swings and resting orders
    def plan(self):
        if self.executor.halted:
            for ticket in self.entries.values():
                ticket.cancel("order budget")
            self.entries, self.trades, self.exits = {}, {}, {}
            return
        self.store.update()
        o, h, l, c = (self.store.data[f] for f in ("open", "high", "low", "close"))
        for t in UNIVERSE:
            if t not in c.columns:
                continue
            last = self.fed.get(t)
            days = c.index if last is None else c.index[c.index > last]
            for d in days:
                bar = (o.at[d, t], h.at[d, t], l.at[d, t], c.at[d, t])
                if np.isfinite(bar).all():
                    self.trackers[t, 1].update(*bar)
                    self.trackers[t, -1].update(*bar)
                self.fed[t] = d
            for d in (1, -1):
                self._refresh_entries(t, d, float(c[t].dropna().iloc[-1]))
        self.store.trim(STORE_ROWS)
        for key, tr in list(self.trades.items()):  # time exit after 20 sessions
            tr["age"] += 1
            if tr["age"] > self.horizon:
                self._close(key, "time exit")
        self.plot("Trades", "Open trades", len(self.trades))

    def _refresh_entries(self, t, d, close):
        tk = self.trackers[t, d]
        levels = tk.levels()
        for r in self.ratios:
            key, level = (t, d, r), levels.get(r)
            ticket = self.entries.get(key)
            if ticket is not None and ticket.status in (OrderStatus.INVALID, OrderStatus.CANCELED):
                self.entries.pop(key)
                ticket = None
            # an order rests in the market only when the level is within reach; moving it does not use the order budget
            near = level is not None and 0 <= d * (close - level) < 1.0 * tk.atr
            if ticket is not None:
                if level is None or d * (close - level) > 3.0 * tk.atr or key in self.trades:
                    ticket.cancel("level gone")
                    self.entries.pop(key, None)
                else:
                    fields = UpdateOrderFields()
                    fields.limit_price = round(level, 2)
                    ticket.update(fields)
            elif near and key not in self.trades and self._has_room():
                qty = int(self.risk * float(self.portfolio.total_portfolio_value) / tk.atr)
                if qty > 0:
                    self.entries[key] = self.limit_order(self.symbols[t], d * qty, round(level, 2), tag=f"{t} {d:+d} {r}")

    def _has_room(self):
        gross = float(self.portfolio.total_absolute_holdings_cost) / float(self.portfolio.total_portfolio_value)
        return gross < self.max_gross and not self.executor.stopped

    # --- fills
    def on_order_event(self, event):
        self.report.on_order(event)
        if event.status != OrderStatus.FILLED:
            return
        for key, ticket in list(self.entries.items()):
            if ticket.order_id == event.order_id:
                t, d, r = key
                tk = self.trackers[t, d]
                tk.mark(r)  # only the first touch of a level counts
                price, unit = float(event.fill_price), tk.atr
                del self.entries[key]
                target = self.limit_order(event.symbol, -event.fill_quantity, round(price + d * unit, 2), tag="target +1 ATR")
                self.trades[key] = dict(qty=float(event.fill_quantity), stop=price - d * unit, age=0, target=target)
                self.exits[target.order_id] = key
                return
        if event.order_id in self.exits:
            key = self.exits.pop(event.order_id)
            if self.trades.pop(key, None):
                self.wins += 1

    # --- stops are watched on every hourly bar
    def on_data(self, data):
        for key, tr in list(self.trades.items()):
            t, d, _ = key
            bar = data.bars.get(self.symbols[t])
            if bar is None:
                continue
            if (d > 0 and float(bar.low) <= tr["stop"]) or (d < 0 and float(bar.high) >= tr["stop"]):
                self._close(key, "stop -1 ATR")
                self.losses += 1

    def _close(self, key, tag):
        tr = self.trades.pop(key)
        self.exits.pop(tr["target"].order_id, None)
        tr["target"].cancel(tag)
        symbol = self.symbols[key[0]]
        if self.securities[symbol].exchange.exchange_open:
            self.market_order(symbol, -tr["qty"], tag=tag)
        else:
            self.market_on_open_order(symbol, -tr["qty"], tag=tag)

    def on_end_of_algorithm(self):
        n = self.wins + self.losses
        self.set_summary_statistic("Target hit rate", f"{self.wins / n:.1%}" if n else "n/a")
        self.report.finish(f"targets {self.wins}, stops {self.losses}, level set {self.ratios}")


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 03",
       "name": "Fibonacci retracements",
       "version": "V2.0",
       "trading": "orders refreshed daily, stops watched hourly",
       "training": "none",
       "window": "14-day ATR, swings up to 250 days",
       "universe": "12 ETFs",
       "data": "ETF hourly and daily bars"}
BACKTEST_START = (2012, 1, 3)
BACKTEST_END = (2025, 12, 31)
INITIAL_CAPITAL = 1_000_000
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
LEVEL_SET = "fib"
SWING_ATR = 3.0  # swing size in ATRs (2, 3 or 5 in the notebook)
RISK_PER_TRADE = 0.0025  # equity lost if one stop is hit
# Fixed settings
HISTORY_START = (2009, 1, 2)
HOLD_SESSIONS, MAX_GROSS = 20, 1.8  # time exit; gross exposure above which no new order is placed
STORE_ROWS = 60  # the swing trackers remember everything older


# ---- E  TABLES USED BY THE ALGORITHM CLASS
# One liquid ETF for each market family studied in the notebook (indices, sectors, bonds, commodities, currencies)
UNIVERSE = ["SPY", "QQQ", "IWM", "EEM", "EWJ", "EWW", "XLE", "XLF", "TLT", "GLD", "USO", "FXE"]
LEVEL_SETS = {"fib": (0.382, 0.500, 0.618), "placebo_low": (0.34, 0.46, 0.58), "placebo_high": (0.42, 0.54, 0.66)}


# ---- F  DEFERRED SCIENTIFIC LIBRARIES


def _load_scientific_libraries():
    """Import inside initialize() and name the library that fails. Returns the versions for the log."""
    global np, pd
    step = ""
    try:
        step = "NumPy"
        import numpy as np
        step = "Pandas"
        import pandas as pd
    except Exception as exc:
        raise RuntimeError(f"{step} dependency failed: {exc}") from exc
    import importlib
    return [f"{m} {importlib.import_module(m).__version__}" for m in ("numpy", "pandas")]


# ---- H  SWING DETECTION
# Causal swing detection and retracement levels, updated one finished daily bar at a time.
#
# A pivot counts only after price has reversed K x ATR away from it, so a level is never drawn with hindsight.
# direction = +1 trades pullbacks in up-legs; direction = -1 mirrors the prices and trades rallies in down-legs.


class SwingTracker:
    def __init__(self, direction, k=3.0, ratios=(0.382, 0.5, 0.618), min_impulse_mult=2.0, max_leg_bars=250):
        self.dir, self.k, self.ratios = direction, k, ratios
        self.min_impulse, self.max_leg = min_impulse_mult * k, max_leg_bars
        self.n, self.atr, self.prev_close, self.tr = 0, np.nan, None, []
        self.mode = 0
        self.leg = None  # active leg: A (start), B (running extreme), age, touched levels

    def update(self, o, h, l, c):
        """Feed one finished bar (raw prices; the mirror is applied here)."""
        if self.dir < 0:
            o, h, l, c = -o, -l, -h, -c
        ready = np.isfinite(self.atr)
        if ready:
            self._zigzag(h, l, self.k * self.atr)
        self._atr(h, l, c)

    def _atr(self, h, l, c):
        tr = h - l if self.prev_close is None else max(h - l, abs(h - self.prev_close), abs(l - self.prev_close))
        self.prev_close, self.n = c, self.n + 1
        if not np.isfinite(self.atr):
            self.tr.append(tr)
            if len(self.tr) == 14:
                self.atr = float(np.mean(self.tr))
        else:
            self.atr += (tr - self.atr) / 14.0  # Wilder smoothing

    def _zigzag(self, h, l, thr):
        confirmed_low = None
        if self.mode == 0:
            if not hasattr(self, "hi"):
                self.hi, self.lo, self.hi_n, self.lo_n, self.since_low = h, l, self.n, self.n, h
                return
            if h > self.hi: self.hi, self.hi_n = h, self.n
            if l < self.lo: self.lo, self.lo_n, self.since_low = l, self.n, h
            self.since_low = max(self.since_low, h)
            if self.hi - self.lo > thr:
                if self.hi_n > self.lo_n:
                    confirmed_low, self.mode = self.lo, 1
                else:
                    self.mode, self.lo, self.since_low = -1, l, h
        elif self.mode == 1:  # rising leg: wait for a reversal down
            if h > self.hi:
                self.hi = h
            elif l < self.hi - thr:
                self.mode, self.lo, self.since_low = -1, l, h
        else:  # falling leg: wait for a reversal up
            if l < self.lo:
                self.lo, self.since_low = l, h
            else:
                self.since_low = max(self.since_low, h)
                if h > self.lo + thr:
                    confirmed_low, self.mode, self.hi = self.lo, 1, h
        # maintain the active leg with this bar
        if self.leg is not None:
            g = self.leg
            g["age"] += 1
            if l < g["A"] or g["age"] > self.max_leg:
                self.leg = None  # origin broken or leg too old
            elif h > g["B"]:
                g["B"], g["touched"] = h, set()  # new extreme: a new pullback episode begins
        if confirmed_low is not None:
            self.leg = {"A": confirmed_low, "B": max(self.since_low, h), "age": 0, "touched": set()}

    def levels(self):
        """{ratio: real price} of the levels that are still untouched in the current pullback."""
        g = self.leg
        if g is None or not np.isfinite(self.atr) or g["B"] - g["A"] < self.min_impulse * self.atr:
            return {}
        return {r: self.dir * (g["B"] - r * (g["B"] - g["A"])) for r in self.ratios if r not in g["touched"]}

    def mark(self, ratio):
        if self.leg is not None:
            self.leg["touched"].add(ratio)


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


class PriceStore:
    """Local table of finished daily bars: loaded once, then only new days are appended."""

    def __init__(self, algo, named, start, fields=("close",), mode=None):
        self.algo, self.named, self.start, self.fields, self.mode = algo, dict(named), start, tuple(fields), mode
        self.data = {f: pd.DataFrame() for f in self.fields}

    def _fetch(self, names, start):
        key = {sid(self.named[n]): n for n in names}
        raw = daily_history(self.algo, [self.named[n] for n in names], start, self.fields, self.mode)
        return {f: d.rename(columns=key) for f, d in raw.items()}

    def add(self, named):
        """Load the full look-back of symbols that are not stored yet."""
        self.named.update({n: s for n, s in named.items() if n not in self.named})
        new = [n for n in self.named if n not in self.data[self.fields[0]].columns]
        if new:
            got = self._fetch(new, self.start)
            for f in self.fields:
                self.data[f] = pd.concat([self.data[f], got[f]], axis=1).sort_index()

    def drop(self, names):
        for n in names:
            self.named.pop(n, None)
        for f in self.fields:
            self.data[f] = self.data[f].drop(columns=[n for n in names if n in self.data[f].columns])

    def update(self):
        names, base = list(self.named), self.data[self.fields[0]]
        if base.empty:
            self.data = self._fetch(names, self.start)
            return
        last = base.index[-1]
        got = self._fetch(names, last - timedelta(days=6))
        ref = got[self.fields[0]]
        if last in ref.index and ((base.loc[last] / ref.loc[last] - 1).abs() > 0.0005).any():  # prices were re-based: reload
            self.data = self._fetch(names, max(self.start, base.index[0] - timedelta(days=7)))
            return
        for f in self.fields:
            fresh = got[f][got[f].index > last]
            if len(fresh):
                self.data[f] = pd.concat([self.data[f], fresh])

    def trim(self, rows):
        self.data = {f: d.iloc[-rows:] for f, d in self.data.items()}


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
