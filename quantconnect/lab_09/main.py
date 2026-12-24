# ==============================================================================
# ALGO TRADING LABS
# Laboratory 09: Structured index payoffs
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: Structured_Products_Index_Options.ipynb
# Strategy: each month hold the structure with the highest certainty equivalent: index, covered call, put, collar or put-spread collar
# Data: SPY shares, SPY options (real quotes), VIX index
# Libraries: listed in section F
# Approximation: American SPY options replace European index options; a daily check repairs early assignment
# Approximation: one-year issuer notes (autocallable and others) are not traded
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab09StructuredPayoffs(QCAlgorithm):

    def initialize(self):
        self.report = LabReport(self)  # the first message says which file is running
        versions = _load_scientific_libraries()
        self.set_start_date(*BACKTEST_START)
        self.set_end_date(*BACKTEST_END)
        self.set_cash(INITIAL_CAPITAL)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        # auto = the selector; or fix one structure: index | call | put | collar | putspread (to rebuild the notebook's benchmarks)
        fixed = {"index": "Index", "call": "Covered call 30d", "put": "Cash-secured put", "collar": "Collar", "putspread": "Put-spread collar"}
        self.fixed = fixed.get(self.get_parameter("structure", STRUCTURE))
        self.forecaster = self.get_parameter("forecast", FORECAST)

        self.spy = self.add_equity("SPY", Resolution.MINUTE, data_normalization_mode=DataNormalizationMode.RAW).symbol
        self.vix = self.add_index("VIX", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        start = datetime(*HISTORY_START)
        self.prices = PriceStore(self, {"SPY": self.spy}, start, ("open", "high", "low", "close"), DataNormalizationMode.ADJUSTED)
        self.vix_store = PriceStore(self, {"VIX": self.vix}, start)
        self.model, self.fit_year = VolForecaster(), None
        self.last_day, self.plan, self.current, self.shares = None, None, None, 0
        self.executor = Executor(self, self.report)

        self.train(self.date_rules.month_start(self.spy), self.time_rules.at(6, 0), self.refit)
        every = self.date_rules.every_day(self.spy)
        self.schedule.on(every, self.time_rules.after_market_open(self.spy, 45), self.choose)
        self.schedule.on(every, self.time_rules.before_market_close(self.spy, 30), self.roll)
        self.schedule.on(every, self.time_rules.before_market_close(self.spy, 12), self.repair)
        self.report.ready(self.spy, versions)

    # --- volatility forecast
    def _data(self):
        for store in (self.prices, self.vix_store):
            store.update()
            store.trim(TRAIN_YEARS * 252 + 300)
        o, h, l, c = (self.prices.frame(f)["SPY"] for f in ("open", "high", "low", "close"))
        return o, h, l, c, self.vix_store.frame()["VIX"].reindex(c.index).ffill()

    def refit(self):
        if self.fit_year == self.time.year:
            return
        o, h, l, c, v = self._data()
        if self.model.fit(features(o, h, l, c, v), target(c)):
            self.fit_year = self.time.year
            self.report.count("volatility fits")
        else:
            self.report.count("volatility fits skipped (too little data)")

    # --- morning of the roll day: pick the next structure
    def _roll_due(self):
        return self.last_day is None or self.time.date() >= self.last_day

    def choose(self):
        if self.executor.halted or not self._roll_due() or not (self.model.ready or self.fixed):
            return
        chain = [c for c in self.option_chain(self.spy)]
        expiry = monthly_expiry(chain, self.time)
        if expiry is None:
            return
        S, r = float(self.securities[self.spy].price), float(self.risk_free_interest_rate_model.get_interest_rate(self.time))
        T, q = (expiry - self.time).days / 365, quotes(chain, expiry)
        o, h, l, c, v = self._data()
        # dividend yield from the gap between total and price returns of the last year is about 1.3-2%; a constant is enough here
        q_yield, best, table = 0.016, None, {}
        sigma = self.model.predict(features(o, h, l, c, v).tail(3), self.forecaster) if self.model.ready else float(v.iloc[-1]) / 100
        shocks = standard_shocks(c)
        for name in ([self.fixed] if self.fixed else MENU):
            st = build(name, q, S, T, r)
            if st is not None:
                table[name] = certainty_equivalent(st, S, T, r, q_yield, sigma, shocks)
                if best is None or table[name] > table[best["name"]]:
                    best = st
        if best is None:
            self.report.count("months without a usable structure")
            return
        for leg in best["legs"]:
            self.add_option_contract(leg["symbol"], Resolution.MINUTE)  # subscribed now so that quotes exist at the roll
        best["expiry"] = expiry
        self.plan = best
        self.report.count(best["name"])
        if self.current is None or self.current["name"] != best["name"]:
            self.report.note(f"forecast vol {sigma:.1%}, VIX {float(v.iloc[-1]):.1f} -> {best['name']}")

    # --- 30 minutes before the close: settle the old, open the new
    def roll(self):
        if self.plan is None or self.executor.stopped or not self._roll_due():
            return
        for leg in (self.current["legs"] if self.current else []):
            if self.portfolio[leg["symbol"]].invested:
                self.market_order(leg["symbol"], -self.portfolio[leg["symbol"]].quantity, tag="roll: close")
        for leg in self.plan["legs"]:
            s = self.securities[leg["symbol"]]
            if float(s.bid_price) <= 0 or float(s.ask_price) <= 0:
                self.report.count("rolls delayed (no quote)")
                return  # try again tomorrow
        S = float(self.securities[self.spy].price)
        lots = int(float(self.portfolio.total_portfolio_value) / (100 * S))  # one unit of index per unit of wealth
        self.shares = 100 * lots * self.plan["idx"]
        self._set_shares("roll: index leg")
        for leg in sorted(self.plan["legs"], key=lambda x: -x["qty"]):  # buy protection before selling options
            self.market_order(leg["symbol"], leg["qty"] * lots, tag=f"{self.plan['name']} K={leg['strike']:.0f}")
        self.current, self.plan = self.plan, None
        day, hours = self.current["expiry"], self.securities[self.spy].exchange.hours
        while not hours.is_date_open(day):  # Saturday dates and holidays
            day -= timedelta(days=1)
        self.last_day = day.date()
        self.plot("Structure", "Menu number", list(MENU).index(self.current["name"]))

    def _set_shares(self, tag):
        move = int(self.shares - self.portfolio[self.spy].quantity)
        if move != 0:
            self.market_order(self.spy, move, tag=tag)

    def repair(self):
        """American options can be assigned early; restore the intended share position if that happens."""
        if self.current is not None and not self.executor.stopped:
            self._set_shares("repair after assignment")

    def on_order_event(self, event):
        self.report.on_order(event)

    def on_end_of_algorithm(self):
        self.report.finish()


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 09",
       "name": "Structured index payoffs",
       "version": "V2.0",
       "trading": "monthly at option expiry",
       "training": "once a year (Ridge + boosting)",
       "window": "rolling 15 years",
       "universe": "SPY and its monthly options",
       "data": "SPY minute bars and options, VIX"}
BACKTEST_START = (2012, 6, 1)
BACKTEST_END = (2025, 12, 31)
INITIAL_CAPITAL = 1_000_000
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
STRUCTURE = "auto"
FORECAST = "ml"  # ml | vix
# Fixed settings
HISTORY_START = (2003, 1, 2)
TRAIN_YEARS = 15  # rolling window, long enough to hold one crisis (V1 used all data)


# ---- F  DEFERRED SCIENTIFIC LIBRARIES


def _load_scientific_libraries():
    """Import inside initialize() and name the library that fails. Returns the versions for the log."""
    global np, pd, HistGradientBoostingRegressor, RidgeCV, make_pipeline, StandardScaler, norm
    step = ""
    try:
        step = "NumPy"
        import numpy as np
        step = "Pandas"
        import pandas as pd
        step = "scikit-learn"
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        step = "SciPy"
        from scipy.stats import norm
    except Exception as exc:
        raise RuntimeError(f"{step} dependency failed: {exc}") from exc
    import importlib
    return [f"{m} {importlib.import_module(m).__version__}" for m in ("numpy", "pandas", "sklearn", "scipy")]


# ---- H  VOLATILITY FORECAST
# Forecast of SPY volatility over the next 21 days: HAR-style features, Ridge and gradient boosting, refit yearly.
H = 21


def features(o, h, l, c, vix):
    lr = np.log(c).diff()
    l2 = lr ** 2
    logrv = lambda n: .5 * np.log(252 * l2.rolling(n).mean().clip(lower=1e-7))
    return pd.DataFrame({
        "rv5": logrv(5), "rv21": logrv(21), "rv63": logrv(63), "vix": np.log(vix / 100), "vix_chg5": np.log(vix).diff(5),
        "vix_vs_year": np.log(vix / vix.rolling(252).mean()),
        "range21": .5 * np.log(252 * (np.log(h / l) ** 2 / (4 * np.log(2))).rolling(21).mean().clip(lower=1e-7)),
        "down_share": (l2 * (lr < 0)).rolling(21).sum() / l2.rolling(21).sum(),
        "ret5": lr.rolling(5).sum(), "ret21": lr.rolling(21).sum(), "ret126": lr.rolling(126).sum(),
        "drawdown": np.log(c / c.rolling(252, min_periods=60).max())})


def target(c):
    l2 = np.log(c).diff() ** 2
    return .5 * np.log(252 * l2.rolling(H).mean().shift(-H).clip(lower=1e-7))  # log volatility of the NEXT 21 days


class VolForecaster:
    ready = False

    def fit(self, X, y):
        ok = X.notna().all(axis=1) & y.notna()  # unfinished targets are missing, so never used
        X, y = X[ok], y[ok]
        if len(X) < 5 * 252:
            return False
        self.shift = float((y - X["vix"]).mean())  # VIX runs above realised volatility
        self.ridge = make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 4, 15))).fit(X, y)
        self.tree = HistGradientBoostingRegressor(max_iter=150, learning_rate=.04, max_depth=3, min_samples_leaf=100,
                                                  l2_regularization=5., random_state=7).fit(X, y)
        self.ready = True
        return True

    def predict(self, x, kind="ml"):
        if kind == "vix":
            return float(np.exp(x["vix"].iloc[-1] + self.shift))
        last = x.iloc[[-1]]
        return float(np.exp((self.ridge.predict(last)[0] + self.tree.predict(last)[0]) / 2))


def standard_shocks(c):
    """Past 21-day returns divided by the volatility that prevailed when they began, standardised."""
    lr = np.log(c).diff()
    s = lr.rolling(H).sum() / (lr.rolling(63).std().shift(H) * np.sqrt(H))
    s = s.replace([np.inf, -np.inf], np.nan).dropna().values
    return (s - s.mean()) / s.std()


# ---- G  OPTION TOOLS
# Black-Scholes, monthly expiries and contract picking from the daily SPY option chain.


def bs_price(S, K, T, r, sigma, cp):
    """cp = +1 call, -1 put."""
    if T <= 0 or sigma <= 0:
        return max(cp * (S - K), 0.0)
    sd = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + r * T) / sd + sd / 2
    return float(cp * (S * norm.cdf(cp * d1) - K * np.exp(-r * T) * norm.cdf(cp * (d1 - sd))))


def bs_delta(S, K, T, r, sigma, cp):
    if T <= 0 or sigma <= 0:
        return float(cp * (S > K) if cp > 0 else -(S < K))
    sd = sigma * np.sqrt(T)
    return float(cp * norm.cdf(cp * ((np.log(S / K) + r * T) / sd + sd / 2)))


def third_friday(year, month):
    first = datetime(year, month, 1)
    return first + timedelta(days=(4 - first.weekday()) % 7 + 14)


def monthly_expiry(chain, today):
    """The next standard monthly expiry in the chain, at least 18 days away. Handles Good Fridays (Thursday) and
    the Saturday dates used until early 2015."""
    dates = sorted({c.expiry for c in chain})
    for k in range(0, 4):
        y, m = divmod(today.year * 12 + today.month - 1 + k, 12)
        tf = third_friday(y, m + 1)
        near = [d for d in dates if abs((d.replace(hour=0, minute=0) - tf).days) <= 1 and (d - today).days >= 18]
        if near:
            return min(near, key=lambda d: abs((d - tf).total_seconds()))
    return None


def quotes(chain, expiry):
    """Contracts of one expiry with a usable implied volatility: (right, strike) -> contract."""
    out = {}
    for c in chain:
        if c.expiry == expiry and 0.03 < float(c.implied_volatility) < 2.0:
            out[1 if c.right == OptionRight.CALL else -1, float(c.strike)] = c
    return out


def by_strike(q, cp, strike):
    keys = [k for s, k in q if s == cp]
    return q[cp, min(keys, key=lambda k: abs(k - strike))] if keys else None


def by_delta(q, cp, target, S, T, r):
    """Contract whose absolute delta is closest to the target."""
    best, gap = None, 9.0
    for (s, k), c in q.items():
        if s == cp:
            g = abs(abs(bs_delta(S, k, T, r, float(c.implied_volatility), cp)) - target)
            if g < gap:
                best, gap = c, g
    return best


# ---- I  THE FIVE STRUCTURES
# The five shapes of profit the selector may hold, and what each is worth under a volatility forecast.
C, P = 1, -1
# idx: index exposure per unit of wealth. legs: (right, quantity, how to pick the strike, value)
MENU = {
    "Index": (1, []),
    "Covered call 30d": (1, [(C, -1, "delta", .30)]),
    "Cash-secured put": (0, [(P, -1, "atm", 1.0)]),
    "Collar": (1, [(P, 1, "delta", .25), (C, -1, "delta", .25)]),
    "Put-spread collar": (1, [(P, 1, "delta", .35), (P, -1, "delta", .10), (C, -1, "delta", .25)])}
RISK_AVERSION, EQUITY_PREMIUM = 3.0, 0.05
OPTION_COST = 0.03  # half-spread: 3% of implied volatility times vega (notebook setting)


def build(name, q, S, T, r):
    """Pick the listed contracts of a structure. Returns None when a leg cannot be found."""
    idx, spec = MENU[name]
    legs = []
    for cp, qty, how, x in spec:
        c = by_strike(q, cp, S * x) if how == "atm" else by_delta(q, cp, x, S, T, r)
        if c is None or c.symbol in [l["symbol"] for l in legs]:
            return None
        iv, k = float(c.implied_volatility), float(c.strike)
        vega = (bs_price(S, k, T, r, iv + .005, cp) - bs_price(S, k, T, r, iv - .005, cp)) / .01
        legs.append(dict(symbol=c.symbol, cp=cp, qty=qty, strike=k, price=bs_price(S, k, T, r, iv, cp), cost=vega * iv * OPTION_COST))
    return dict(name=name, idx=idx, legs=legs)


def certainty_equivalent(st, S, T, r, q_yield, sigma, shocks):
    """Annual certainty equivalent of a structure if volatility is sigma. shocks: standardised past monthly returns."""
    x = np.exp(sigma * np.sqrt(T) * shocks)
    ST = S * x * np.exp((r - q_yield + EQUITY_PREMIUM) * T) / x.mean()
    y = st["idx"] * (ST - S * np.exp((r - q_yield) * T))
    for l in st["legs"]:
        y = y + l["qty"] * (np.maximum(l["cp"] * (ST - l["strike"]), 0) - l["price"] * np.exp(r * T)) - abs(l["qty"]) * l["cost"]
    w = np.maximum(1 + y / S, .02)
    g = RISK_AVERSION
    return float((np.mean(w ** (1 - g)) ** (1 / (1 - g)) - 1) / T)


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

    def frame(self, field="close"):
        return self.data[field].ffill(limit=5)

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
