# ==============================================================================
# ALGO TRADING LABS
# Laboratory 12: Long-short equity factors
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: Lab_12_Long_Short_Equity.ipynb
# Strategy: value, momentum, quality, investment and size in one score; long the best, short the worst; neutral to beta, size and sector
# Data: SPY constituents, Morningstar statements, daily equity bars
# Libraries: listed in section F
# Approximation: size exposure uses market value and residuals use a market model, because Fama-French factors are not available
# Approximation: 30 names per side instead of the whole index
# Approximation: the machine-learning scores are not included
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab12LongShortFactors(QCAlgorithm):

    def initialize(self):
        self.report = LabReport(self)  # the first message says which file is running
        versions = _load_scientific_libraries()
        self.set_start_date(*BACKTEST_START)
        self.set_end_date(*BACKTEST_END)
        self.set_cash(INITIAL_CAPITAL)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.universe_settings.resolution = Resolution.DAILY
        self.score_name = self.get_parameter("score", SCORE)
        self.n_side = self.get_parameter("names_per_side", NAMES_PER_SIDE)
        self.speed = self.get_parameter("speed", SPEED)
        self.leg = self.get_parameter("leg_exposure", LEG_EXPOSURE)

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.members, self.weights = [], pd.Series(dtype=float)
        self.store = PriceStore(self, {"SPY": self.spy}, datetime(*HISTORY_START))
        self.known = {}
        self.executor = Executor(self, self.report)
        self.add_universe(self.universe.etf(self.spy, self.universe_settings, self._members))
        self.schedule.on(self.date_rules.month_start(self.spy), self.time_rules.at(8, 0), self.rebalance)
        self.report.ready(self.spy, versions)

    def _members(self, constituents):
        self.members = [c.symbol for c in constituents]
        return []

    def rebalance(self):
        if self.executor.halted:
            return
        if len(self.members) < MIN_NAMES:
            self.report.count("months waiting for index members")
            return
        named = {sid(s): s for s in self.members}
        self.known.update(named)
        gone = [n for n in self.store.named if n not in named and n != "SPY" and n not in self.weights.index]
        self.store.drop(gone)
        self.store.add(named)  # five years of history for new members only
        self.store.update()
        self.store.trim(STORE_ROWS)
        px = self.store.frame()
        chars = price_characteristics(px[[n for n in named if n in px.columns]], px["SPY"])
        books = {sid(f.symbol): accounting(f) for f in self.fundamentals([named[n] for n in chars.index]) if f is not None and f.has_fundamental_data}
        table = chars.join(pd.DataFrame(books).T.astype(float), how="inner")
        table = table[table["sector"] > 0].replace([np.inf, -np.inf], np.nan)
        if len(table) < MIN_NAMES:
            self.report.count("months without enough fundamentals")
            return
        self.report.count("monthly books")
        w = neutral_weights(composite(table, self.score_name), table, self.n_side, cap=1.6 / self.n_side)
        if len(self.weights):
            names = self.weights.index.union(w.index)
            w = (1 - self.speed) * self.weights.reindex(names).fillna(0) + self.speed * w.reindex(names).fillna(0)
            w = w[w.index.isin(table.index) & (w.abs() > 0.004)]  # leave the index, or fade out, and the position closes
        w = w * 2 / w.abs().sum()
        w = w - w.mean()  # dollar-neutral after the small names are dropped
        self.weights = w
        for n in w.index:
            self.add_security(self.known[n], Resolution.DAILY)
        self.executor.rebalance({self.known[n]: self.leg * x for n, x in w.items()}, self.score_name)
        t = table.loc[w.index]
        self.plot("Neutrality", "Estimated beta", float((w * t["beta"]).sum()))
        self.plot("Neutrality", "Net dollars", float(w.sum()))
        self.plot("Book", "Names", len(w))
        if self.time.month in (1, 7):
            self.report.note(f"{len(table)} companies ranked, {len(w)} held, beta {(w * t['beta']).sum():+.3f}")

    def on_order_event(self, event):
        self.report.on_order(event)

    def on_end_of_algorithm(self):
        self.report.finish()


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 12",
       "name": "Long-short equity factors",
       "version": "V2.0",
       "trading": "monthly, half-way to the new book",
       "training": "none (ranks and projections)",
       "window": "rolling 5 years",
       "universe": "S&P 500 members",
       "data": "SPY constituents, Morningstar fundamentals, daily bars"}
BACKTEST_START = (2015, 1, 2)
BACKTEST_END = (2025, 12, 31)
INITIAL_CAPITAL = 2_000_000
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
MIN_TRADE = 0.0075  # smallest trade, as a share of equity
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
SCORE = "five_style"  # five_style | price | momentum | value | quality | defensive ...
NAMES_PER_SIDE = 30
SPEED = 0.5  # move half-way to the new book each month (notebook, cell 7)
LEG_EXPOSURE = 0.90  # long and short exposure as a share of equity
# Fixed settings
HISTORY_START = (2009, 11, 2)
STORE_ROWS = 1320  # five years plus two months
MIN_NAMES = 50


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


# ---- H  CHARACTERISTICS, SCORES AND NEUTRAL WEIGHTS
# Characteristics, style scores and factor-neutral weights for one month-end.
FINANCIALS = 103


def xrank(s):
    """Rank to [-1, 1]; missing stays missing."""
    n = s.count()
    return 2 * (s.rank() - 0.5) / n - 1 if n else s


def num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) and v != 0 else np.nan
    except Exception:
        return np.nan


def price_characteristics(px, spy):
    """px: adjusted closes (rows = days), last row = signal date. Uses up to five years of history."""
    r = px.pct_change(fill_method=None)
    y, m = r.iloc[-252:], spy.pct_change(fill_method=None).iloc[-252:]
    ok = y.count() >= 200
    y0, mc = y.fillna(0.0), m - m.mean()
    b = (y0.sub(y0.mean()).mul(mc, axis=0)).sum() / (mc ** 2).sum()
    a = y0.mean() - b * m.mean()
    e = y0 - a - pd.DataFrame(np.outer(m, b), y0.index, y0.columns)  # market-model residuals
    lag = lambda k: px.iloc[-1 - k] if len(px) > k else pd.Series(np.nan, px.columns)
    c = pd.DataFrame({
        "mom_12_1": lag(21) / lag(252) - 1, "mom_6_1": lag(21) / lag(126) - 1,
        "resid_mom": (e + a).iloc[:-21].sum() / (e.std() * np.sqrt(231) + 1e-9),
        "high_52w": px.iloc[-1] / px.iloc[-252:].max(),
        "reversal_1m": -(lag(0) / lag(21) - 1), "lt_reversal": -(lag(252) / lag(1260) - 1),
        "low_beta": -b, "low_vol": -y0.iloc[-63:].std(), "low_ivol": -e.std(),
        "low_max": -pd.Series(np.sort(y0.iloc[-21:].values, axis=0)[-5:].mean(0), y0.columns)})
    c["beta"] = 0.6 * b + 0.4  # shrink towards one
    return c[ok & px.iloc[-1].notna()]


def accounting(f):
    """Point-in-time Morningstar numbers for one company."""
    inc, bal, cf = (getattr(f.financial_statements, k) for k in ("income_statement", "balance_sheet", "cash_flow_statement"))
    me, be, ta = num(f.market_cap), num(bal.stockholders_equity.value), num(bal.total_assets.value)
    ni, op = num(inc.net_income_common_stockholders.twelve_months), num(inc.operating_income.twelve_months)
    cfo = num(cf.operating_cash_flow.twelve_months)
    return {"sector": int(f.asset_classification.morningstar_sector_code or 0), "log_cap": np.log(me) if me > 0 else np.nan,
            "book_to_market": be / me, "earnings_yield": ni / me, "cash_yield": cfo / me,
            "op_profit_assets": (op if np.isfinite(op) else ni) / ta, "roe": ni / be if be > 0.02 * ta else np.nan,
            "low_accruals": (cfo - ni) / ta, "low_asset_growth": -num(f.operation_ratios.total_assets_growth.one_year),
            "small_size": -np.log(me) if me > 0 else np.nan}


STYLES = {
    "momentum": ["mom_12_1", "mom_6_1", "resid_mom", "high_52w"], "defensive": ["low_beta", "low_vol", "low_ivol", "low_max"],
    "reversal": ["reversal_1m"], "value": ["book_to_market", "earnings_yield", "cash_yield"],
    "quality": ["op_profit_assets", "roe", "low_accruals"], "investment": ["low_asset_growth"], "size": ["small_size"],
    "value_proxy": ["lt_reversal"]}
COMPOSITES = {"five_style": ["value", "momentum", "quality", "investment", "size"],  # with accounts (main strategy)
              "price": ["momentum", "value_proxy", "defensive", "reversal"]}  # price-only composite


def composite(table, name):
    ranks = {k: xrank(table[k]) for keys in STYLES.values() for k in keys if k in table}
    style = {s: xrank(sum(ranks[k].fillna(0) for k in keys if k in ranks)) for s, keys in STYLES.items()}
    if name in style:
        return style[name]
    return xrank(sum(style[s].fillna(0) for s in COMPOSITES[name]))


def neutral_weights(score, table, n_side, cap):
    """$1 long and $1 short that follow the score after removing beta, size and sector (least-squares projection).

    The notebook holds every index member. Free accounts have an order budget, so only the n_side strongest
    names of each side are used and the projection is repeated on that shorter list.
    """
    s = score.reindex(table.index).dropna()
    s = s[table.loc[s.index, ["beta", "log_cap"]].notna().all(axis=1)]

    def controls(ix):
        t = table.loc[ix]
        size = t["log_cap"] - t["log_cap"].mean()
        cols = [np.ones(len(ix)), t["beta"].values, size.values]
        cols += [(t["sector"] == k).astype(float).values for k in sorted(t["sector"].unique())[:-1]]
        q, rr = np.linalg.qr(np.column_stack(cols))
        return q[:, np.abs(np.diag(rr)) > 1e-8]

    q = controls(s.index)
    w = pd.Series(s.values - q @ (q.T @ s.values), s.index)
    pick = w.sort_values().index
    if len(pick) > 2 * n_side:
        pick = pick[:n_side].append(pick[-n_side:])
    w, q = w[pick], controls(pick)
    x = w.values
    for _ in range(25):
        x = x - q @ (q.T @ x)
        x = x * 2 / np.abs(x).sum()
        if np.abs(x).max() <= cap * 1.02:
            break
        x = np.clip(x, -cap, cap)
    x = x - q @ (q.T @ x)
    return pd.Series(x * 2 / np.abs(x).sum(), pick)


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
