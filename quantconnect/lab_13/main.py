# ==============================================================================
# ALGO TRADING LABS
# Laboratory 13: Volatility risk premium
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: Lab_13_Volatility_Trading.ipynb
# Strategy: compare implied volatility with a HAR + VIX forecast; sell or buy the monthly at-the-money straddle; hedge delta daily
# Data: SPY shares, SPY options (real quotes), VIX index
# Libraries: listed in section F
# Approximation: realised variance uses daily ranges plus overnight gaps
# Approximation: GJR-GARCH is not included
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab13VolatilityPremium(QCAlgorithm):

    def initialize(self):
        self.report = LabReport(self)  # the first message says which file is running
        versions = _load_scientific_libraries()
        self.set_start_date(*BACKTEST_START)
        self.set_end_date(*BACKTEST_END)
        self.set_cash(INITIAL_CAPITAL)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        # rule = sell when implied > forecast, buy when implied < forecast | short | short_wings | long | scaled
        self.mode = self.get_parameter("mode", MODE)
        self.kind = self.get_parameter("forecast", FORECAST)
        self.band = self.get_parameter("band", BAND)
        self.notional = self.get_parameter("notional", NOTIONAL)
        self.wing_sd, self.hedge_band = WING_SD, HEDGE_BAND
        self.executor, self.side = Executor(self, self.report), None

        self.spy = self.add_equity("SPY", Resolution.MINUTE, data_normalization_mode=DataNormalizationMode.RAW).symbol
        vix = self.add_index("VIX", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        start = datetime(*HISTORY_START)
        self.prices = PriceStore(self, {"SPY": self.spy}, start, ("open", "high", "low", "close"), DataNormalizationMode.ADJUSTED)
        self.vix = PriceStore(self, {"VIX": vix}, start)
        self.models, self.last_day, self.plan, self.legs, self.units = VolModels(), None, None, [], 0

        self.train(self.date_rules.month_start(self.spy), self.time_rules.at(6, 0), self.refit)
        every = self.date_rules.every_day(self.spy)
        self.schedule.on(every, self.time_rules.after_market_open(self.spy, 45), self.choose)
        self.schedule.on(every, self.time_rules.before_market_close(self.spy, 30), self.roll)
        self.schedule.on(every, self.time_rules.before_market_close(self.spy, 12), self.hedge)
        self.report.ready(self.spy, versions)

    # --- forecast
    def _data(self):
        for store in (self.prices, self.vix):
            store.update()
            store.trim(TRAIN_YEARS * 252 + 100)
        o, h, l, c = (self.prices.frame(f)["SPY"] for f in ("open", "high", "low", "close"))
        return o, h, l, c, self.vix.frame()["VIX"].reindex(c.index).ffill()

    def refit(self):
        self.report.count("volatility fits" if self.models.fit(*self._data()) else "volatility fits skipped (too little data)")

    def _roll_due(self):
        return self.last_day is None or self.time.date() >= self.last_day

    # --- expiry-day morning: choose strike and side
    def choose(self):
        if self.executor.halted or not self._roll_due() or not self.models.ready:
            return
        chain = [c for c in self.option_chain(self.spy)]
        expiry = monthly_expiry(chain, self.time)
        if expiry is None:
            return
        q, S = quotes(chain, expiry), float(self.securities[self.spy].price)
        call = by_strike(q, 1, S)
        put = q.get((-1, float(call.strike))) if call is not None else None
        if put is None:
            self.report.count("days without a usable straddle")
            return
        iv = (float(call.implied_volatility) + float(put.implied_volatility)) / 2
        forecast = self.models.predict(*(x.tail(200) for x in self._data()), self.kind)
        if not (np.isfinite(forecast) and forecast > 0):
            self.report.count("invalid forecasts")
            return
        edge = float(np.log(iv / forecast))
        side = {"rule": -1.0 if edge > self.band else (1.0 if edge < -self.band else 0.0), "short": -1.0, "short_wings": -1.0,
                "long": 1.0, "scaled": -min(1.0, 0.15 / forecast)}[self.mode]
        legs = [(call, 1), (put, 1)]
        if self.mode == "short_wings":  # long protection 1.5 implied standard deviations away
            w = self.wing_sd * iv * np.sqrt((expiry - self.time).days / 365)
            legs += [(by_strike(q, 1, S * np.exp(w)), -1), (by_strike(q, -1, S * np.exp(-w)), -1)]
        for c, _ in legs:
            self.add_option_contract(c.symbol, Resolution.MINUTE)
        self.plan = dict(expiry=expiry, side=side, legs=[dict(symbol=c.symbol, cp=1 if c.right == OptionRight.CALL else -1,
                                                             strike=float(c.strike), qty=k) for c, k in legs])
        self.report.count(f"months {'short' if side < 0 else 'long' if side > 0 else 'flat'}")
        if side != self.side:
            self.side = side
            self.report.note(f"implied {iv:.1%}, forecast {forecast:.1%}, edge {edge:+.2f} -> position {side:+.2f}")
        self.plot("Volatility", "Implied", 100 * iv)
        self.plot("Volatility", "Forecast", 100 * forecast)

    # --- 30 minutes before the close: close the old straddle, open the new
    def roll(self):
        if self.plan is None or self.executor.stopped or not self._roll_due():
            return
        for leg in self.legs:
            if self.portfolio[leg["symbol"]].invested:
                self.market_order(leg["symbol"], -self.portfolio[leg["symbol"]].quantity, tag="expiry: close")
        self.legs = []
        for leg in self.plan["legs"]:
            s = self.securities[leg["symbol"]]
            if float(s.bid_price) <= 0 or float(s.ask_price) <= 0:
                self.report.count("rolls delayed (no quote)")
                return  # try again tomorrow
        S = float(self.securities[self.spy].price)
        lots = int(abs(self.plan["side"]) * self.notional * float(self.portfolio.total_portfolio_value) / (100 * S))
        sign = int(np.sign(self.plan["side"]))
        if lots > 0 and sign != 0:
            for leg in sorted(self.plan["legs"], key=lambda x: -sign * x["qty"]):  # buys first
                self.market_order(leg["symbol"], sign * leg["qty"] * lots, tag="straddle" if leg["qty"] > 0 else "wing")
            self.legs = [dict(l, expiry=self.plan["expiry"]) for l in self.plan["legs"]]
        day, hours = self.plan["expiry"], self.securities[self.spy].exchange.hours
        while not hours.is_date_open(day):  # Saturday dates and holidays
            day -= timedelta(days=1)
        self.last_day, self.plan = day.date(), None

    # --- daily delta hedge with SPY shares
    def hedge(self):
        if self.executor.stopped:
            return
        S, r = float(self.securities[self.spy].price), float(self.risk_free_interest_rate_model.get_interest_rate(self.time))
        delta, gross = 0.0, 0.0
        for leg in self.legs:
            qty = float(self.portfolio[leg["symbol"]].quantity)  # zero if the option was assigned early
            if qty == 0:
                continue
            s = self.securities[leg["symbol"]]
            T = max((leg["expiry"] - self.time).total_seconds() / 86400, 0.02) / 365
            iv = implied_vol((float(s.bid_price) + float(s.ask_price)) / 2, S, leg["strike"], T, r, leg["cp"])
            delta += qty * 100 * bs_delta(S, leg["strike"], T, r, iv if np.isfinite(iv) else 0.15, leg["cp"])
            gross += abs(qty) * 100
        want = -int(round(delta))
        move = want - int(self.portfolio[self.spy].quantity)
        if move != 0 and (gross == 0 or abs(move) > self.hedge_band * gross / 2):
            self.market_order(self.spy, move, tag="delta hedge")

    def on_order_event(self, event):
        self.report.on_order(event)

    def on_end_of_algorithm(self):
        self.report.finish()


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 13",
       "name": "Volatility risk premium",
       "version": "V2.0",
       "trading": "monthly straddle, daily delta hedge",
       "training": "monthly (HAR regression + boosting)",
       "window": "rolling 15 years",
       "universe": "SPY and its monthly options",
       "data": "SPY minute bars and options, VIX"}
BACKTEST_START = (2012, 6, 1)
BACKTEST_END = (2025, 12, 31)
INITIAL_CAPITAL = 1_000_000
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
MODE = "rule"
FORECAST = "har_vix"  # har_vix | boosting | average
BAND = 0.05  # trade only if implied and forecast differ by 5%
NOTIONAL = 1.0  # value of the shares controlled / equity
# Fixed settings
HISTORY_START = (2003, 1, 2)
TRAIN_YEARS = 15  # rolling window, long enough to hold one crisis (V1 used all data)
WING_SD, HEDGE_BAND = 1.5, 0.02


# ---- F  DEFERRED SCIENTIFIC LIBRARIES


def _load_scientific_libraries():
    """Import inside initialize() and name the library that fails. Returns the versions for the log."""
    global np, pd, HistGradientBoostingRegressor, norm
    step = ""
    try:
        step = "NumPy"
        import numpy as np
        step = "Pandas"
        import pandas as pd
        step = "scikit-learn"
        from sklearn.ensemble import HistGradientBoostingRegressor
        step = "SciPy"
        from scipy.stats import norm
    except Exception as exc:
        raise RuntimeError(f"{step} dependency failed: {exc}") from exc
    import importlib
    return [f"{m} {importlib.import_module(m).__version__}" for m in ("numpy", "pandas", "sklearn", "scipy")]


# ---- H  VOLATILITY MODELS
# Forecasts of SPY volatility over the next 21 trading days (annualised). Refit monthly on finished targets only.
H, ANN = 21, 252


def daily_variance(o, h, l, c):
    """Range-based daily variance (Garman-Klass) plus the overnight gap."""
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    return (gk.clip(lower=0) + np.log(o / c.shift()) ** 2).clip(lower=1e-8)


def har_features(o, h, l, c, vix):
    dv, r = daily_variance(o, h, l, c), np.log(c).diff()
    lv = lambda s: .5 * np.log(ANN * s)
    x = pd.DataFrame({"day": lv(dv), "week": lv(dv.rolling(5).mean()), "month": lv(dv.rolling(21).mean()), "vix": np.log(vix / 100)})
    extra = pd.DataFrame({"quarter": lv(dv.rolling(63).mean()), "ret5": r.rolling(5).sum(), "ret21": r.rolling(21).sum(),
                          "down": (r.clip(upper=0) ** 2).rolling(21).sum() / (r ** 2).rolling(21).sum(), "vix_chg": np.log(vix).diff(5)})
    return x, extra


def realised_target(c):
    r2 = np.log(c).diff() ** 2
    return np.sqrt(ANN * r2.rolling(H).mean().shift(-H).clip(lower=1e-7))


class VolModels:
    ready = False

    def fit(self, o, h, l, c, vix):
        x, extra = har_features(o, h, l, c, vix)
        y = np.log(realised_target(c))
        full = x.join(extra)
        ok = full.replace([np.inf, -np.inf], np.nan).notna().all(axis=1) & y.notna()
        if ok.sum() < 1000:
            return False
        X, Y = np.c_[np.ones(ok.sum()), x[ok].values], y[ok].values
        self.b = np.linalg.lstsq(X, Y, rcond=None)[0]
        self.smear = np.mean(np.exp(2 * (Y - X @ self.b)))  # turns a log forecast into an unbiased variance
        self.tree = HistGradientBoostingRegressor(max_iter=150, learning_rate=.04, max_depth=3, min_samples_leaf=100,
                                                  l2_regularization=5., random_state=13).fit(full[ok], Y)
        self.smear_t = np.mean(np.exp(2 * (Y - self.tree.predict(full[ok]))))
        self.ready = True
        return True

    def predict(self, o, h, l, c, vix, kind="har_vix"):
        x, extra = har_features(o, h, l, c, vix)
        har = float(np.sqrt(np.exp(2 * (np.r_[1, x.iloc[-1].values] @ self.b)) * self.smear))
        if kind == "har_vix":
            return har
        t = float(np.sqrt(np.exp(2 * self.tree.predict(x.join(extra).iloc[[-1]])[0]) * self.smear_t))
        return t if kind == "boosting" else (har + t) / 2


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


def implied_vol(price, S, K, T, r, cp):
    """Bisection on the Black-Scholes price; NaN when the quote is below intrinsic value."""
    if price <= max(cp * (S - K * np.exp(-r * T)), 0) or T <= 0:
        return float("nan")
    lo, hi = 0.005, 4.0
    for _ in range(45):
        mid = (lo + hi) / 2
        if bs_price(S, K, T, r, mid, cp) > price:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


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
