# ==============================================================================
# ALGO TRADING LABS
# Laboratory 04: S&P 500 pairs trading
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: SP500_Pairs_Trading_Benchmark.ipynb
# Strategy: every six months find the 20 most cointegrated same-sector pairs; open at 2 sd, close at the mean, stop at 4
# Data: SPY constituents, Morningstar sector codes, daily equity bars
# Libraries: listed in section F
# Approximation: Morningstar sectors replace GICS sectors
# Approximation: Kalman, clustering, PCA and Claude variants are not included
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class
from collections import defaultdict
import hashlib
import itertools


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab04PairsTrading(QCAlgorithm):

    def initialize(self):
        self.report = LabReport(self)  # the first message says which file is running
        versions = _load_scientific_libraries()
        self.set_start_date(*BACKTEST_START)
        self.set_end_date(*BACKTEST_END)
        self.set_cash(INITIAL_CAPITAL)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.universe_settings.resolution = Resolution.DAILY
        self.method = self.get_parameter("method", METHOD)
        self.n_stocks = self.get_parameter("n_stocks", N_STOCKS)
        self.n_pairs = self.get_parameter("n_pairs", N_PAIRS)
        self.form_days, self.trade_days = FORM_DAYS, TRADE_DAYS
        self.leverage = self.get_parameter("gross", GROSS)

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.members, self.pairs, self.age = [], [], 10 ** 6
        self.known, self.active, self.last_target = {}, {}, {}  # sid -> Symbol; sid -> weight
        self.executor = Executor(self, self.report)
        self.add_universe(self.universe.etf(self.spy, self.universe_settings, self._members))
        self.schedule.on(self.date_rules.every_day(self.spy), self.time_rules.at(8, 0), self.trade)
        self.report.ready(self.spy, versions)

    def _members(self, constituents):
        """Point-in-time index membership. Nothing is subscribed here; only selected pairs are."""
        self.members = [c.symbol for c in constituents]
        return []

    # --- every six months: new formation window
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
        self.report.note(f"{len(px.columns)} stocks, {len(cands)} pairs tested, {len(self.pairs)} selected")
        return True

    # --- every morning, on yesterday's closes
    def trade(self):
        if self.executor.halted:
            return
        self.age += 1
        if self.age >= self.trade_days:
            if not self.form():
                self.report.count("days waiting for index members")
                return
            self.report.count("formation windows")
            self.age = 0
        if not self.pairs:
            return
        close = daily_history(self, list(self.active.values()), self.time - timedelta(days=6))["close"]
        if close.empty:
            self.report.count("days without prices")
            return
        last = close.ffill(limit=2).iloc[-1]
        target, open_pairs = defaultdict(float), 0
        final_day = self.age == self.trade_days - 1  # flat at the end of the trading window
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
        for s in changes.removed_securities:  # delisted or dropped names must not linger
            if s.invested:
                self.liquidate(s.symbol, tag="removed")

    def on_order_event(self, event):
        self.report.on_order(event)

    def on_end_of_algorithm(self):
        self.report.finish()


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 04",
       "name": "S&P 500 pairs trading",
       "version": "V2.0",
       "trading": "daily check, trades only when a pair opens or closes",
       "training": "new pairs every 126 sessions",
       "window": "252-day formation window",
       "universe": "random draw of 200 index members",
       "data": "SPY constituents, Morningstar sectors, daily bars"}
BACKTEST_START = (2011, 1, 3)
BACKTEST_END = (2025, 12, 31)
INITIAL_CAPITAL = 1_000_000
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
MIN_TRADE = 0.0005  # smallest trade, as a share of equity
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
METHOD = "coint"  # coint | distance | correlation
N_STOCKS = 200  # fixed random draw from the index on each date
N_PAIRS = 20
GROSS = 1.0  # gross exposure when all pair slots are open
# Fixed settings
FORM_DAYS, TRADE_DAYS = 252, 126


# ---- F  DEFERRED SCIENTIFIC LIBRARIES


def _load_scientific_libraries():
    """Import inside initialize() and name the library that fails. Returns the versions for the log."""
    global np, pd, mackinnonp
    step = ""
    try:
        step = "NumPy"
        import numpy as np
        step = "Pandas"
        import pandas as pd
        step = "statsmodels"
        from statsmodels.tsa.adfvalues import mackinnonp
    except Exception as exc:
        raise RuntimeError(f"{step} dependency failed: {exc}") from exc
    import importlib
    return [f"{m} {importlib.import_module(m).__version__}" for m in ("numpy", "pandas", "statsmodels")]


# ---- H  COINTEGRATION AND DISTANCE STATISTICS
# Pair statistics on a one-year formation window: Engle-Granger, half-life, distance and correlation.


def eg_test(Y, X):
    """Engle-Granger on many pairs at once. Y, X: (days, pairs) log prices. ADF with one lag on the residuals."""
    ym, xm = Y.mean(0), X.mean(0)
    beta = ((X - xm) * (Y - ym)).sum(0) / ((X - xm) ** 2).sum(0)
    alpha = ym - beta * xm
    e = Y - alpha - beta * X
    de = np.diff(e, axis=0)
    y, x1, x2 = de[1:], e[1:-1], de[:-1]
    s11, s22, s12 = (x1 * x1).sum(0), (x2 * x2).sum(0), (x1 * x2).sum(0)
    s1y, s2y = (x1 * y).sum(0), (x2 * y).sum(0)
    det = s11 * s22 - s12 ** 2
    g, d = (s22 * s1y - s12 * s2y) / det, (s11 * s2y - s12 * s1y) / det
    sig2 = ((y - g * x1 - d * x2) ** 2).sum(0) / (y.shape[0] - 2)
    t = g / np.sqrt(sig2 * s22 / det)
    return beta, alpha, e, t


def half_life(e):
    lag, de = e[:-1], np.diff(e, axis=0)
    lc = lag - lag.mean(0)
    phi = (lc * (de - de.mean(0))).sum(0) / (lc ** 2).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((phi < 0) & (phi > -1), -np.log(2) / np.log1p(phi), np.inf)


def candidate_pairs(prices, sectors):
    """Every within-sector pair of the formation window with all its statistics."""
    px = prices.dropna(axis=1)
    names = [n for n in px.columns if n in sectors]
    px = px[names]
    ia, ib = [], []
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(sectors[n], []).append(i)
    for ix in groups.values():
        for a, b in itertools.combinations(ix, 2):
            ia.append(a); ib.append(b)
    if not ia:
        return pd.DataFrame()
    ia, ib = np.array(ia), np.array(ib)
    lp, nrm = np.log(px.values), px.values / px.values[0]
    beta, alpha, e, t = eg_test(lp[:, ia], lp[:, ib])
    r = np.diff(lp, axis=0)
    z = (r - r.mean(0)) / r.std(0)
    spread = nrm[:, ia] - nrm[:, ib]
    c = pd.DataFrame({"a": [names[i] for i in ia], "b": [names[i] for i in ib], "beta": beta, "alpha": alpha, "adf_t": t,
                      "hl": half_life(e), "mu": e.mean(0), "sd": e.std(0), "corr": (z[:, ia] * z[:, ib]).mean(0),
                      "ssd": (spread ** 2).sum(0), "d_mu": spread.mean(0), "d_sd": spread.std(0),
                      "a0": px.values[0][ia], "b0": px.values[0][ib]})
    return c.replace([np.inf, -np.inf], np.nan).dropna(subset=["beta", "adf_t", "sd"])


def select(cands, method, n_pairs):
    """COINT: p < 5% and a half-life of 1 to 63 days (the notebook's practitioner baseline). DISTANCE: Gatev et al."""
    if cands.empty:
        return cands
    if method == "distance":
        return cands.nsmallest(n_pairs, "ssd")
    if method == "correlation":
        return cands.nlargest(n_pairs, "corr")
    short = cands[cands["adf_t"] < -2.5].copy()  # the slow p-value is only needed for plausible pairs
    short["p"] = [mackinnonp(t, regression="c", N=2) for t in short["adf_t"]]
    short = short[(short["p"] < 0.05) & short["hl"].between(1, 63)]
    return short.nsmallest(n_pairs, "p")


# ---- I  ONE PAIR
# One pair during its six-month trading window: open at 2 sd, close at the mean, stop at 4 sd.


class PairTrade:
    def __init__(self, row, method, entry=2.0, exit_z=0.0, stop=4.0):
        self.row, self.method = row, method
        self.entry, self.exit_z, self.stop = entry, exit_z, stop
        self.pos, self.cooling = 0, False
        self.a, self.b = row["a"], row["b"]

    def zscore(self, pa, pb):
        r = self.row
        if self.method == "coint":
            return (np.log(pa) - r["beta"] * np.log(pb) - r["alpha"] - r["mu"]) / r["sd"]
        return (pa / r["a0"] - pb / r["b0"] - r["d_mu"]) / r["d_sd"]

    def weights(self):
        """Gross exposure of one, split by the hedge ratio (cointegration) or evenly (distance)."""
        if self.method == "coint":
            k = 1 + abs(self.row["beta"])
            return 1 / k, -self.row["beta"] / k
        return 0.5, -0.5

    def step(self, pa, pb):
        """New position for today: +1 long A / short B, -1 the reverse, 0 flat."""
        z = self.zscore(pa, pb) if pa > 0 and pb > 0 else np.nan
        if not np.isfinite(z):
            self.pos = 0
            return self.pos
        if abs(z) < self.entry:
            self.cooling = False  # after a stop, wait until the spread calms down
        if (self.pos == -1 and z <= self.exit_z) or (self.pos == 1 and z >= -self.exit_z):
            self.pos = 0
        if self.pos != 0 and abs(z) >= self.stop:
            self.pos, self.cooling = 0, True
        if self.pos == 0 and not self.cooling and self.entry < abs(z) < self.stop:
            self.pos = -1 if z > 0 else 1
        return self.pos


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

    def rebalance(self, targets, tag="", close_missing=True):
        """targets: {Symbol: weight}. Trades below MIN_TRADE of equity are skipped, unless they close a position."""
        if self.halted:
            return
        algo, plan, trades = self.algo, dict(targets), []
        equity = float(algo.portfolio.total_portfolio_value)
        if close_missing:
            for h in algo.portfolio.values():
                if h.invested and h.symbol not in plan:
                    plan[h.symbol] = 0.0
        for symbol, w in plan.items():
            if not algo.securities.contains_key(symbol):
                continue
            price = float(algo.securities[symbol].price)
            if price <= 0 or not np.isfinite(w):
                self.report.count("targets skipped (no price or weight)")
                continue
            held = float(algo.portfolio[symbol].quantity)
            want = int(w * equity / price)
            move = want - held
            if move != 0 and (abs(move) * price >= MIN_TRADE * equity or want == 0):
                trades.append((move * price, symbol, move))
        if not self._over_budget(len(trades)):
            for _, symbol, move in sorted(trades, key=lambda t: t[0]):  # sales first, then purchases
                self.send(symbol, move, tag)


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
