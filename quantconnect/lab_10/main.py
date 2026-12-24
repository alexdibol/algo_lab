# ==============================================================================
# ALGO TRADING LABS
# Laboratory 10: Credit style blend
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: Credit_Trading_CDS_ML_Agentic_Claude.ipynb
# Strategy: carry, value, momentum, equity lead and compression on rate-hedged high yield, combined at a 5% risk target
# Data: daily bars of HYG, LQD, IEI, IEF, SPY; VIX index
# Libraries: listed in section F
# Approximation: HYG hedged with IEI stands in for CDX high yield
# Approximation: spreads are measured with fund distribution yields, which react more slowly than quoted spreads
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab10CreditStyles(QCAlgorithm):

    def initialize(self):
        self.report = LabReport(self)  # the first message says which file is running
        versions = _load_scientific_libraries()
        self.set_start_date(*BACKTEST_START)
        self.set_end_date(*BACKTEST_END)
        self.set_cash(INITIAL_CAPITAL)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.mode = MODES[self.get_parameter("strategy", STRATEGY)]

        self.symbols = {t: self.add_equity(t, Resolution.DAILY).symbol for t in TRADED + ["SPY"]}
        vix = self.add_index("VIX", Resolution.DAILY).symbol
        self.set_benchmark(self.symbols["HYG"])
        start = datetime(*HISTORY_START)
        self.total = PriceStore(self, self.symbols, start, mode=DataNormalizationMode.ADJUSTED)  # with distributions
        self.price = PriceStore(self, self.symbols, start, mode=DataNormalizationMode.SPLIT_ADJUSTED)  # without them
        self.vix = PriceStore(self, {"VIX": vix}, start)
        self.executor = Executor(self, self.report)
        self.rate = ShortRate(self)
        self.schedule.on(self.date_rules.every_day(self.symbols["SPY"]), self.time_rules.at(8, 0), self.trade)
        self.report.ready(self.symbols["SPY"], versions)

    def trade(self):
        if self.executor.halted:
            return
        for s in (self.total, self.price, self.vix):
            s.update()
            s.trim(STORE_ROWS)
        total = self.total.frame()
        price = self.price.frame().reindex(total.index)
        vix = self.vix.frame()["VIX"].reindex(total.index).ffill()
        if "HYG" not in total or total["HYG"].count() < 500:
            self.report.count("days waiting for history")
            return
        cash = (self.rate.series(total.index[-3000:]) / 252).reindex(total.index).bfill()
        pos, beta, ret = positions(total, price, vix, cash)
        weights, styles = blend_weights(pos, beta, ret, self.mode)
        equity = float(self.portfolio.total_portfolio_value)
        gap = sum(abs(w - float(self.portfolio[self.symbols[t]].holdings_value) / equity) for t, w in weights.items())
        if gap > max(REBALANCE_BAND * sum(abs(w) for w in weights.values()), MIN_GAP):  # no-trade band; the package trades as a whole
            self.executor.rebalance({self.symbols[t]: w for t, w in weights.items()}, self.mode)
        for k, x in styles.items():
            self.plot("Style positions", k, float(x))
        self.plot("Net credit", "HY package", weights["HYG"])

    def on_order_event(self, event):
        self.report.on_order(event)

    def on_end_of_algorithm(self):
        self.report.finish()


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 10",
       "name": "Credit style blend",
       "version": "V2.0",
       "trading": "daily decision, 25% no-trade band",
       "training": "none (rolling statistics)",
       "window": "rolling 3,300 days",
       "universe": "HYG, LQD, IEI, IEF",
       "data": "ETF daily bars, VIX, policy rate"}
BACKTEST_START = (2010, 1, 4)
BACKTEST_END = (2025, 12, 31)
INITIAL_CAPITAL = 1_000_000
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
MIN_TRADE = 0.01  # smallest trade, as a share of equity
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
STRATEGY = "blend"
# Fixed settings
HISTORY_START = (2002, 8, 1)  # LQD and IEF exist since July 2002
STORE_ROWS = 3300  # the value style compares with ten years and needs one more to start
REBALANCE_BAND, MIN_GAP = 0.25, 0.10


# ---- E  TABLES USED BY THE ALGORITHM CLASS
TRADED = ["HYG", "LQD", "IEI", "IEF"]
MODES = {"blend": "blend", "premium": "Premium", "stress_exit": "Premium + stress exit", "carry": "Carry", "value": "Value",
         "momentum": "Momentum", "equity_lead": "Equity lead", "compression": "Compression"}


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


# ---- H  CREDIT STYLES
# Five credit styles on a rate-hedged high-yield position. Every line uses past data only.
#
# "Selling protection" on CDX HY is rebuilt as: long HYG, short 0.80 IEI. That leaves the return paid for credit risk.
VOL_TARGET, MAX_LEV, BAND = 0.05, 2.0, 0.20
HEDGE = {"HYG": ("IEI", 0.80), "LQD": ("IEF", 1.10)}  # duration match used in the notebook
DELAY = 1  # signal at one close, traded at the next open


def vol(r, hl=42):
    return r.ewm(halflife=hl, min_periods=60).std() * 252 ** .5


def zscore(s, win):
    m = win // 3
    return (s - s.rolling(win, min_periods=m).mean()) / s.rolling(win, min_periods=m).std()


def trend(r, n):
    return r.rolling(n).sum() / (r.rolling(n).std() * n ** .5)


def distribution_yield(total, price, n=252):
    """Trailing one-year distributions / price, from the gap between total-return and price-only series."""
    return (total / total.shift(n)) / (price / price.shift(n)) - 1


def build(sig, r, v=None):
    """Signal in [-1, 1] times the notional that carries 5% risk; trades only after a 20% drift."""
    unit = (VOL_TARGET / (vol(r) if v is None else v)).clip(upper=MAX_LEV).fillna(0).values
    want, cur, out = (sig.clip(-1, 1).fillna(0).values * unit), 0.0, np.zeros(len(r))
    for i, (x, full) in enumerate(zip(want.tolist(), unit.tolist())):
        if abs(x - cur) > BAND * full or (x == 0 and cur != 0):
            cur = x
        out[i] = cur
    return pd.Series(out, r.index)


def term_ratio(vix):
    """Stand-in for VIX / VIX3M: three-month volatility is placed between today's VIX and its one-year median."""
    long_run = vix.rolling(252, min_periods=60).median() * 1.10
    return vix / np.sqrt(0.60 * vix ** 2 + 0.40 * long_run ** 2)


def positions(total, price, vix, cash):
    """total / price: dividend-adjusted and unadjusted closes. cash: daily short rate.
    Returns the table of style positions (notional / capital), the beta used by Compression and style returns."""
    R = total.pct_change()
    ex = {t: R[t] - k * R[h] - (1 - k) * cash for t, (h, k) in HEDGE.items()}
    hy, ig, eq = ex["HYG"].fillna(0), ex["LQD"].fillna(0), (R["SPY"] - cash).fillna(0)

    # Spread proxies built from fund distributions (the notebook reads Moody's Baa spread from FRED)
    hy_spread = distribution_yield(total["HYG"], price["HYG"]) - distribution_yield(total["IEI"], price["IEI"])
    ig_spread = distribution_yield(total["LQD"], price["LQD"]) - distribution_yield(total["IEF"], price["IEF"])
    weekly = ig_spread[ig_spread.index.dayofweek == 4]
    value = ((weekly - weekly.rolling(520, min_periods=260).mean()) / weekly.rolling(520, min_periods=260).std())
    value = value.reindex(total.index, method="ffill")

    beta = hy.rolling(252, min_periods=126).cov(ig) / ig.rolling(252, min_periods=126).var()
    b = beta.shift(1).fillna(1.5).clip(.5, 3)
    rv = hy - b * ig  # high yield against investment grade
    sig = {
        "Carry": zscore(hy_spread / vol(hy).shift(1), 756),  # paid well per unit of risk, against three years
        "Value": value,  # spread wide against its own ten years
        "Momentum": (trend(hy, 63) + trend(hy, 126) + trend(hy, 252)) / 3,
        "Equity lead": trend(eq, 21),  # last month's equity move spills into credit
        "Compression": trend(rv, 126)}
    ret = {k: (rv if k == "Compression" else hy) for k in sig}
    pos = pd.DataFrame({k: build(sig[k], ret[k]) for k in sig})
    calm = (term_ratio(vix).rolling(5).mean() < 1.0).astype(float)
    pos["Premium"] = build(pd.Series(1.0, hy.index), hy)  # always sell protection
    pos["Premium + stress exit"] = build(calm, hy)  # ... except when short-dated volatility spikes
    ret["Premium"] = ret["Premium + stress exit"] = hy
    return pos, b, pd.DataFrame(ret)


STYLES = ["Carry", "Value", "Momentum", "Equity lead", "Compression"]


def blend_weights(pos, b, ret, mode):
    """Turn the last row of style positions into ETF weights. mode: blend, or the name of one style."""
    cols = STYLES if mode == "blend" else [mode]
    pnl = (pos[cols].shift(DELAY + 1) * ret[cols]).mean(axis=1)  # the blend's own past, for its risk target
    v = float(vol(pnl[pnl.ne(0).cumsum() > 0]).iloc[-1]) if (pnl != 0).sum() > 80 else np.nan
    scale = min(VOL_TARGET / v, 3.0) if np.isfinite(v) and v > 0 and mode == "blend" else 1.0
    last = pos[cols].iloc[-1] / len(cols) * scale
    hy_n = float(last.sum())  # every style is long or short the HY package
    ig_n = -float(last.get("Compression", 0.0)) * float(b.iloc[-1])  # Compression also shorts the IG package
    w = {"HYG": hy_n, "IEI": -HEDGE["HYG"][1] * hy_n, "LQD": ig_n, "IEF": -HEDGE["LQD"][1] * ig_n}
    gross = sum(abs(x) for x in w.values())
    return {k: x * min(1.0, 1.9 / gross) if gross > 0 else 0.0 for k, x in w.items()}, last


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


class ShortRate:
    """LEAN's built-in policy rate as a series. Each day is looked up only once."""

    def __init__(self, algo):
        self.model, self.known = algo.risk_free_interest_rate_model, {}

    def series(self, index):
        for d in index:
            if d not in self.known:
                self.known[d] = float(self.model.get_interest_rate(d.to_pydatetime()))
        return pd.Series([self.known[d] for d in index], index)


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
