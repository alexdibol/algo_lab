# ==============================================================================
# ALGO TRADING LABS
# Laboratory 06: Fundamental quality and value
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: fundamentals_sp500_haiku.ipynb
# Strategy: score 200 companies each quarter on quality, value, improvement and discipline; hold the best 40
# Data: SPY constituents, Morningstar statements, daily equity bars
# Libraries: listed in section F
# Approximation: Morningstar statements replace SEC filings
# Approximation: analyst ratings are not available, so the score without analysts is used
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class
import hashlib


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab06Fundamentals(QCAlgorithm):

    def initialize(self):
        self.report = LabReport(self)  # the first message says which file is running
        versions = _load_scientific_libraries()
        self.set_start_date(*BACKTEST_START)
        self.set_end_date(*BACKTEST_END)
        self.set_cash(INITIAL_CAPITAL)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.universe_settings.resolution = Resolution.DAILY
        self.strategy = self.get_parameter("strategy", STRATEGY)
        self.n_universe = self.get_parameter("n_universe", N_UNIVERSE)
        self.n_hold = self.get_parameter("n_hold", N_HOLD)
        self.sell_rank = self.get_parameter("sell_rank", SELL_RANK)

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.members, self.archive, self.book = [], [], {}
        self.executor = Executor(self, self.report)
        self.add_universe(self.universe.etf(self.spy, self.universe_settings, self._members))
        # signals use the last close of February, May, August and November; orders fill at the next open
        self.schedule.on(self.date_rules.month_start(self.spy), self.time_rules.at(8, 0), self.rebalance)
        self.report.ready(self.spy, versions)

    def _members(self, constituents):
        self.members = [c.symbol for c in constituents]  # membership as it was on this day
        return []

    def rebalance(self):
        if self.time.month not in (3, 6, 9, 12) or not self.members:
            return
        by_sid = {sid(s): s for s in self.members}
        now, caps = {}, {}
        for f in self.fundamentals(self.members):
            if f is not None and f.has_fundamental_data:
                now[sid(f.symbol)] = snapshot(f)
        year_ago = self.archive[-4] if len(self.archive) >= 4 else None
        self.archive = (self.archive + [now])[-5:]
        if year_ago is None:
            return
        # the same lottery number for a company on every date keeps the sample stable without looking ahead
        draw = sorted((n for n in now if now[n]["sector"]), key=lambda n: hashlib.md5(f"fundamentals-2026|{n}".encode()).hexdigest())
        sample = draw[:self.n_universe]
        if len(sample) < self.n_hold:
            self.report.count("quarters without enough fundamentals")
            return
        self.report.count("quarterly selections")
        table = pd.DataFrame({n: ratios(now[n], year_ago.get(n)) for n in sample}).T.astype(float)
        ranked = score(table, self.strategy)
        held = {n for n, s in self.book.items() if self.portfolio[s].invested}
        chosen = choose(ranked, held, self.n_hold, self.sell_rank)
        for n in chosen:
            self.add_security(by_sid[n], Resolution.DAILY)
        self.book = {n: by_sid[n] for n in chosen}
        self.executor.rebalance({s: 0.98 / self.n_hold for s in self.book.values()}, self.strategy)
        self.plot("Selection", "Companies ranked", len(ranked))
        self.plot("Selection", "Kept from last quarter", len(held & set(chosen)))
        self.report.note(f"ranked {len(ranked)}, new names {len(set(chosen) - held)}")

    def on_order_event(self, event):
        self.report.on_order(event)

    def on_end_of_algorithm(self):
        self.report.finish()


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 06",
       "name": "Fundamental quality and value",
       "version": "V2.0",
       "trading": "quarterly",
       "training": "none (equal weights, nothing fitted)",
       "window": "5 quarterly snapshots",
       "universe": "200 index members drawn by lottery",
       "data": "SPY constituents, Morningstar fundamentals, daily bars"}
BACKTEST_START = (2014, 1, 2)  # first year only collects the year-ago statements
BACKTEST_END = (2025, 12, 31)
INITIAL_CAPITAL = 1_000_000
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
MIN_TRADE = 0.001  # smallest trade, as a share of equity
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
STRATEGY = "fundamentals"  # fundamentals | strongest | quality | value | improvement | discipline
N_UNIVERSE = 200  # companies drawn by lottery from the index
N_HOLD = 40
SELL_RANK = 60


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


# ---- H  SCORES
# From Morningstar statements to four score families. Equal weights everywhere; nothing is fitted.
FINANCIALS = 103  # Morningstar sector code for banks, insurers, brokers
FAMILIES = {  # +1: more is better, -1: less is better
    "Quality": {"gross_prof": 1, "oper_prof": 1, "cash_prof": 1, "roa": 1, "roe": 1, "accruals": -1, "leverage": -1},
    "Value": {"earn_yield": 1, "fcf_yield": 1, "book_price": 1},
    "Improvement": {"rev_growth": 1, "d_gross": 1, "d_roa": 1},
    "Discipline": {"asset_growth": -1, "share_growth": -1}}
STRATEGIES = {
    "fundamentals": (["Quality", "Value", "Improvement", "Discipline"], 3),  # strength AND price: the main strategy
    "strongest": (["Quality", "Improvement"], 2),  # ignores the price paid
    "quality": (["Quality"], 1), "value": (["Value"], 1), "improvement": (["Improvement"], 1), "discipline": (["Discipline"], 1)}


def num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) and v != 0 else np.nan
    except Exception:
        return np.nan


def ratio(a, b, positive=True):
    return a / b if np.isfinite(a) and np.isfinite(b) and (b > 0 if positive else b != 0) else np.nan


def snapshot(f):
    """Raw accounting numbers as Morningstar publishes them on this day (point in time)."""
    inc, bal, cf = (getattr(f.financial_statements, k) for k in ("income_statement", "balance_sheet", "cash_flow_statement"))
    ttm = lambda field: num(field.twelve_months)
    s = dict(sector=int(f.asset_classification.morningstar_sector_code or 0), cap=num(f.market_cap),
             rev=ttm(inc.total_revenue), gp=ttm(inc.gross_profit), cogs=ttm(inc.cost_of_revenue), ebit=ttm(inc.operating_income),
             ni=ttm(inc.net_income_common_stockholders), cfo=ttm(cf.operating_cash_flow), capex=ttm(cf.capital_expenditure),
             assets=num(bal.total_assets.value), equity=num(bal.stockholders_equity.value), debt=num(bal.long_term_debt.value),
             shares=num(f.earning_reports.diluted_average_shares.three_months))
    if not np.isfinite(s["gp"]):
        s["gp"] = s["rev"] - s["cogs"]
    return s


def ratios(now, ago):
    """All fifteen ratios. 'ago' is the snapshot taken four quarters earlier (may be missing)."""
    ago = ago or {}
    old = lambda k: ago.get(k, np.nan)
    bank = now["sector"] == FINANCIALS
    na = lambda v: np.nan if bank else v  # these ratios mean little for banks and insurers
    cap = now["cap"] if now["cap"] > 1e9 else np.nan
    A = now["assets"]
    capex = abs(now["capex"]) if np.isfinite(now["capex"]) else 0.0
    return dict(sector=now["sector"],
        gross_prof=na(ratio(now["gp"], A)), oper_prof=na(ratio(now["ebit"], A)), cash_prof=na(ratio(now["cfo"], A)),
        roa=ratio(now["ni"], A), roe=ratio(now["ni"], now["equity"]) if bank else np.nan,
        accruals=na(ratio(now["ni"] - now["cfo"], A)), leverage=na(ratio(now["debt"], A)),
        earn_yield=ratio(now["ni"], cap), fcf_yield=na(ratio(now["cfo"] - capex, cap)),
        book_price=ratio(now["equity"], cap) if now["equity"] > 0 else np.nan,
        rev_growth=ratio(now["rev"], old("rev")) - 1,
        d_gross=na(ratio(now["gp"], A) - ratio(old("gp"), old("assets"))), d_roa=ratio(now["ni"], A) - ratio(old("ni"), old("assets")),
        asset_growth=ratio(A, old("assets")) - 1, share_growth=ratio(now["shares"], old("shares")) - 1)


def rank01(x):
    """Percentile rank centred on zero."""
    n = x.count()
    return x.rank(pct=True) - (n + 1) / (2 * max(n, 1))


def score(table, strategy):
    """table: one row per company with the ratios and its sector. Returns one number per company, best first."""
    ranks = {}
    for parts in FAMILIES.values():
        for col in parts:
            g = table.groupby("sector")[col]
            inside = g.transform(rank01)  # compare a bank with banks, a utility with utilities
            ranks[col] = inside.where(g.transform("count") >= 5, rank01(table[col]))
    fam = {}
    for name, parts in FAMILIES.items():
        m = pd.DataFrame({c: sign * ranks[c] for c, sign in parts.items()})
        fam[name] = rank01(m.mean(axis=1).where(m.notna().sum(axis=1) >= 2))
    cols, need = STRATEGIES[strategy]
    m = pd.DataFrame(fam)[cols]
    return rank01(m.fillna(0).mean(axis=1).where(m.notna().sum(axis=1) >= need)).dropna().sort_values(ascending=False)


def choose(scores, held, n_hold, sell_rank):
    """Buy the best n_hold, but keep a current holding until it falls below sell_rank. This cuts trading."""
    top = list(scores.index)
    keep = [t for t in top[:sell_rank] if t in held][:n_hold]
    return keep + [t for t in top if t not in keep][:n_hold - len(keep)]


# ---- K  EXECUTION


def sid(symbol):
    """Stable text key of a Symbol."""
    return str(symbol.id)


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
