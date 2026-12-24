# ==============================================================================
# ALGO TRADING LABS
# Laboratory 14: Optimal execution
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: Lab_14_Market_Microstructure_and_Execution.ipynb
# Strategy: trade a large order with an Almgren-Chriss schedule and score TWAP, VWAP, adaptive VWAP and POV on the same prices
# Data: AAPL minute trades and minute bid/ask quotes
# Libraries: listed in section F
# Approximation: impact is estimated from minute flow, because order-book depth is not available
# Approximation: judge it by implementation shortfall, not by the return of the account
# Approximation: passive orders and machine-learning tilts are not included
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab14OptimalExecution(QCAlgorithm):

    def initialize(self):
        self.report = LabReport(self)  # the first message says which file is running
        versions = _load_scientific_libraries()
        self.set_start_date(*BACKTEST_START)
        self.set_end_date(*BACKTEST_END)
        self.set_cash(INITIAL_CAPITAL)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        ticker = self.get_parameter("ticker", TICKER)
        self.policy = self.get_parameter("policy", POLICY)
        self.participation = self.get_parameter("participation", PARTICIPATION)
        self.urgency = self.get_parameter("urgency", URGENCY)
        self.start_min, self.T = START_MINUTE, CHILDREN
        self.executor = Executor(self, self.report)

        equity = self.add_equity(ticker, Resolution.MINUTE, data_normalization_mode=DataNormalizationMode.RAW)
        self.stock, self.slippage = equity.symbol, ImpactSlippage()
        equity.set_slippage_model(self.slippage)
        self.set_benchmark(self.stock)
        self.memory, self.job, self.side = MarketMemory(), None, 1
        self.results = {p: [] for p in POLICIES}
        self.real = []
        self.schedule.on(self.date_rules.every_day(self.stock), self.time_rules.before_market_close(self.stock, 1), self.end_day)
        self.report.ready(self.stock, versions)

    def on_data(self, data):
        bar = data.bars.get(self.stock)
        if bar is None:
            return
        minute = (self.time.hour * 60 + self.time.minute) - 570  # minutes since 09:30 at the end of this bar
        if minute < 1 or minute > 390:
            return
        quote = data.quote_bars.get(self.stock)
        spread = float(quote.ask.close) - float(quote.bid.close) if quote is not None and quote.ask is not None and quote.bid is not None else 0.01
        self.memory.add_minute(minute, float(bar.close), float(bar.volume), max(spread, 0.0))
        k, off = divmod(minute - self.start_min, BUCKET)
        if off != 0:
            return
        if k == 0 and self.memory.ready and self.job is None:
            self._arrive(float(bar.close))
        if self.job is not None and 0 <= k < self.T:
            self._slice(k, float(bar.close), max(spread, 0.0))
        elif self.job is not None and k == self.T:
            self._score()

    # --- the parent order reaches the desk at 11:00
    def _arrive(self, price):
        if self.executor.halted:
            return
        par = self.memory.calibrate()
        a = self.start_min // BUCKET
        shape, seen = par["profile"], self.memory.vol[:a]
        expected = shape[a:a + self.T] * seen.sum() / max(shape[:a].sum(), 1.0)  # today's volume so far scales the forecast
        X = int(self.participation * expected.sum() / 100) * 100
        X = min(X, int(0.9 * float(self.portfolio.total_portfolio_value) / price))
        if self.side < 0:
            X = int(self.portfolio[self.stock].quantity)  # sell what was bought the day before
        if X < 100:
            self.report.count("days without an order")
            self.side = 1
            return
        self.job = dict(price=price, X=X, par=par, a=a, sent=0, cash=0.0, real_shares=0,
                        plans={p: Schedule(p, X, expected, self.urgency) for p in POLICIES},
                        impact={p: ImpactState(par["lam"]) for p in POLICIES}, cost={p: 0.0 for p in POLICIES})

    def _slice(self, k, mid, spread):
        """Every schedule trades on the same price path and pays half-spread plus the impact of its own flow."""
        j, a = self.job, self.job["a"]
        seen, expected = self.memory.vol[:a + k], j["par"]["profile"][:a + k]
        for p in POLICIES:
            n = j["plans"][p].child(k, seen, expected)
            extra = j["impact"][p].charge(n)
            j["cost"][p] += n * (self.side * (mid - j["price"]) + spread / 2 + extra)
            if p == self.policy:
                shares = int(round(n)) if k < self.T - 1 else j["X"] - j["sent"]
                shares = min(shares, j["X"] - j["sent"])
                if shares > 0:
                    self.slippage.next_cost = float(extra)
                    j["sent"] += shares
                    self.market_order(self.stock, self.side * shares, tag=f"{p} {k + 1}/{self.T}")

    def on_order_event(self, event):
        self.report.on_order(event)
        if event.status == OrderStatus.FILLED and self.job is not None:
            self.job["cash"] += float(event.fill_price) * abs(float(event.fill_quantity))
            self.job["real_shares"] += abs(float(event.fill_quantity))

    # --- 13:00: implementation shortfall in basis points
    def _score(self):
        j, base = self.job, self.job["X"] * self.job["price"]
        for p in POLICIES:
            self.results[p].append(1e4 * j["cost"][p] / base)
        if j["real_shares"] > 0:
            self.real.append(1e4 * self.side * (j["cash"] / j["real_shares"] / j["price"] - 1))
            self.plot("Shortfall, bps", "Traded order", self.real[-1])
        for p in POLICIES:
            self.plot("Average shortfall, bps", p, float(np.mean(self.results[p])))
        self.side, self.job = -self.side, None

    def end_day(self):
        self.memory.end_day()
        self.job = None

    def on_end_of_algorithm(self):
        lines = []
        for p in POLICIES:
            r = np.array(self.results[p])
            if len(r):
                worst = r[r >= np.quantile(r, .95)].mean()
                self.set_summary_statistic(f"{p} mean / risk bps", f"{r.mean():.2f} / {r.std():.2f}")
                lines.append(f"{p:14s} mean {r.mean():6.2f} bps | sd {r.std():6.2f} | worst 5% {worst:6.2f} | orders {len(r)}")
        if self.real:
            lines.append(f"LEAN fills ({self.policy}) mean {np.mean(self.real):.2f} bps | sd {np.std(self.real):.2f}")
        self.report.finish(*lines)


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 14",
       "name": "Optimal execution",
       "version": "V2.0",
       "trading": "24 five-minute child orders a day",
       "training": "impact and volume profile recalibrated daily",
       "window": "rolling 20 days",
       "universe": "one stock (AAPL)",
       "data": "minute trades and quotes"}
BACKTEST_START = (2023, 1, 3)
BACKTEST_END = (2024, 3, 28)  # 24 child orders a day: 15 months stay well inside the order budget
INITIAL_CAPITAL = 400_000_000  # an institutional parent order
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
TICKER = "AAPL"
POLICY = "ac"  # the schedule that is really traded
PARTICIPATION = 0.10  # parent size / volume expected in the window
URGENCY = 1.5
# Fixed settings
START_MINUTE, CHILDREN = 90, 24  # 11:00 to 13:00 New York, five-minute child orders


# ---- E  TABLES USED BY THE ALGORITHM CLASS
POLICIES = ["ac", "twap", "vwap", "vwap_adaptive", "pov"]


class ImpactSlippage:
    """Charges LEAN's fills with the same price-impact estimate that the schedules are scored with."""

    def __init__(self):
        self.next_cost = 0.0


# ---- F  DEFERRED SCIENTIFIC LIBRARIES


def _load_scientific_libraries():
    """Import inside initialize() and name the library that fails. Returns the versions for the log."""
    global np
    step = ""
    try:
        step = "NumPy"
        import numpy as np
    except Exception as exc:
        raise RuntimeError(f"{step} dependency failed: {exc}") from exc
    import importlib
    return [f"{m} {importlib.import_module(m).__version__}" for m in ("numpy",)]


# ---- H  MARKET IMPACT
# Trading-cost parameters measured from the last days of minute quotes and trades, and the cost of a child order.
BUCKET, PER_DAY = 5, 78  # five-minute buckets, 78 in a regular session
PERMANENT, HALF_LIFE = 0.40, 5.0  # share of impact that never fades; minutes for the rest to halve


class MarketMemory:
    """Rolling 20-day record: volume, move and spread of every five-minute bucket, and signed minute flow."""

    def __init__(self, days=20):
        self.days, self.history, self.flow = days, [], []
        self.reset()

    def reset(self):
        self.vol, self.move, self.spread = np.zeros(PER_DAY), np.zeros(PER_DAY), np.full(PER_DAY, np.nan)
        self.last, self.today_flow = None, []

    def add_minute(self, minute, close, volume, spread):
        """minute: minutes since 09:30 at the END of the bar."""
        k = min((minute - 1) // BUCKET, PER_DAY - 1)
        self.vol[k] += volume
        if self.last is not None:
            d = close - self.last
            self.move[k] += d
            self.today_flow.append((np.sign(d) * volume, d))  # tick rule on minute bars
        self.spread[k] = spread if not np.isfinite(self.spread[k]) else 0.8 * self.spread[k] + 0.2 * spread
        self.last = close

    def end_day(self):
        if self.vol.sum() > 0:
            self.history = (self.history + [(self.vol, self.move, self.spread)])[-self.days:]
            self.flow = (self.flow + [np.array(self.today_flow)])[-self.days:]
        self.reset()

    @property
    def ready(self):
        return len(self.history) >= 10

    def calibrate(self):
        """What the desk knows before the order arrives."""
        vol = np.array([h[0] for h in self.history])
        f = np.concatenate([x for x in self.flow if len(x)])
        x, y = f[:, 0] - f[:, 0].mean(), f[:, 1] - f[:, 1].mean()
        slope = float((x * y).sum() / max((x * x).sum(), 1e-9))  # Kyle's lambda, $ per share of net flow
        return dict(profile=vol.mean(0), sigma=float(np.array([h[1] for h in self.history]).std()),
                    half_spread=float(np.nanmean([h[2] for h in self.history]) / 2), lam=max(slope, 1e-10))


class ImpactState:
    """Permanent and decaying price impact left behind by our own earlier child orders ($ per share)."""

    def __init__(self, lam):
        self.lam, self.perm, self.temp = lam, 0.0, 0.0
        self.decay = 0.5 ** (BUCKET / HALF_LIFE)

    def charge(self, shares):
        """Average extra price paid on this child, then update the state."""
        now = self.perm + self.temp + 0.5 * self.lam * shares
        self.perm += PERMANENT * self.lam * shares
        self.temp = (self.temp + (1 - PERMANENT) * self.lam * shares) * self.decay
        return now


# ---- I  FIVE SCHEDULES
# Five ways to slice a parent order. A decision for bucket k only sees buckets that are already finished.


def almgren_chriss(X, T, urgency):
    """Almgren and Chriss (2000). urgency = kappa x T: 0 is TWAP, larger values trade earlier to cut risk."""
    if urgency < 1e-6:
        return np.full(T, X / T)
    j = np.arange(T + 1)
    left = X * np.sinh(urgency * (1 - j / T)) / np.sinh(urgency)
    return -np.diff(left)


class Schedule:
    def __init__(self, name, X, expected, urgency=1.5):
        """expected: volume forecast for each bucket of the order window, made before the order starts."""
        self.name, self.X, self.left, self.expected, self.T = name, float(X), float(X), expected, len(expected)
        self.rate = X / expected.sum()
        self.base = {"twap": np.full(self.T, X / self.T), "vwap": X * expected / expected.sum(),
                     "ac": almgren_chriss(X, self.T, urgency)}.get(name)

    def child(self, k, seen_today, expected_today):
        """seen_today / expected_today: realised and forecast volume of the finished buckets since the open."""
        if k >= self.T - 1:
            n = self.left  # must finish
        elif self.name == "pov":
            n = self.rate * float(np.mean(seen_today[-3:])) if len(seen_today) else self.rate * self.expected[k]
            if k >= self.T - 4:
                n = max(n, self.left / (self.T - k))  # completion rule near the end
        elif self.name == "vwap_adaptive":
            long = seen_today.sum() / max(expected_today.sum(), 1.0)
            short = seen_today[-3:].sum() / max(expected_today[-3:].sum(), 1.0)
            now = (0.5 * long + 0.5 * short) * self.expected[k]
            later = long * self.expected[k + 1:].sum()
            n = self.left * now / max(now + later, 1e-9)
        else:
            rest = self.base[k:].sum()
            n = self.left * self.base[k] / rest if rest > 0 else 0.0
        n = float(np.clip(n, 0, self.left))
        self.left -= n
        return n


# ---- K  EXECUTION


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
