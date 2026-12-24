# ==============================================================================
# ALGO TRADING LABS
# Laboratory 08: Yield-curve trading
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: Yield_Curve_Trading.ipynb
# Strategy: trade the 2s10s and 5s30s slopes and a factor-neutral butterfly, sized by DV01, on carry, momentum, value and policy
# Data: ZT, ZF, ZN and ZB futures; built-in policy rate
# Libraries: listed in section F
# Approximation: yields are implied from futures prices with approximate maturities
# Approximation: the three-month bill is the policy rate less a fixed gap
# Approximation: the ridge, boosting and Claude layers are not included
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab08YieldCurve(QCAlgorithm):

    def initialize(self):
        self.report = LabReport(self)  # the first message says which file is running
        versions = _load_scientific_libraries()
        _initialize_constants()
        self.set_start_date(*BACKTEST_START)
        self.set_end_date(*BACKTEST_END)
        self.set_cash(INITIAL_CAPITAL)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.book = CurveBook(self.get_parameter("signal", SIGNAL))
        self.executor, self.rate = Executor(self, self.report), ShortRate(self)
        self.futures = {T: self.add_future(r, Resolution.HOUR, extended_market_hours=False, data_mapping_mode=DataMappingMode.OPEN_INTEREST,
                                           data_normalization_mode=DataNormalizationMode.RAW, contract_depth_offset=0) for T, r in ROOTS.items()}
        self.raw, self.change, self.held = pd.DataFrame(), pd.DataFrame(), {}
        self.fly, self.fly_month = None, None
        self.schedule.on(self.date_rules.every_day(self.futures[10].symbol), self.time_rules.at(11, 0), self.trade)
        self.report.ready(self.futures[10].symbol, versions)

    # --- data
    def _closes(self, start, mode):
        names = {str(f.symbol.id): T for T, f in self.futures.items()}
        df = self.history([f.symbol for f in self.futures.values()], start, self.time, Resolution.DAILY, contract_depth_offset=0,
                          data_mapping_mode=DataMappingMode.OPEN_INTEREST, data_normalization_mode=mode)
        if df is None or len(df) == 0 or "close" not in df.columns:
            return pd.DataFrame()
        close, out = df["close"], {}
        level = close.index.names.index("symbol") if "symbol" in close.index.names else -2
        for key, s in close.groupby(level=level):
            T = names.get(str(key.id) if hasattr(key, "id") else str(key))
            if T is not None:
                s = pd.Series(s.values, pd.DatetimeIndex(s.index.get_level_values(-1)).normalize())
                out[T] = s.groupby(level=0).last()
        return pd.DataFrame(out).reindex(columns=LEGS)

    def _update(self):
        start = datetime(*HISTORY_START) if self.raw.empty else self.raw.index[-1] - timedelta(days=12)
        raw = self._closes(start, DataNormalizationMode.RAW)
        adj = self._closes(start, DataNormalizationMode.BACKWARDS_PANAMA_CANAL)  # shifts, so daily differences stay true
        if len(raw) < 2 or len(adj) < 2:
            return False
        change = adj.reindex(raw.index).diff()
        if self.raw.empty:
            self.raw, self.change = raw, change
            return True
        new = raw.index > self.raw.index[-1]
        self.raw = pd.concat([self.raw, raw[new]]).iloc[-STORE_ROWS:]
        self.change = pd.concat([self.change, change[new]]).iloc[-STORE_ROWS:]
        return bool(new.any())

    def _bill(self, index):
        """Three-month rate proxy. LEAN ships the Fed's primary credit rate, which sat about 0.75 points above bills until
        March 2020 and about 0.15 points above them since."""
        gap = np.where(index < pd.Timestamp(2020, 3, 16), 0.0075, 0.0015)
        return (self.rate.series(index) - gap).clip(lower=0.0001)

    # --- yesterday's closes decide, 11:00 New York trades
    def trade(self):
        if self.executor.halted:
            return
        if not self._update():
            self.report.count("days without new prices")
            return
        raw = self.raw.ffill(limit=3).dropna()
        if len(raw) < MIN_ROWS:
            self.report.count("days waiting for history")
            return
        change = self.change.reindex(raw.index).fillna(0.0)
        bill = self._bill(raw.index)
        Y, U, C, D = curve_tables(raw, change, bill)
        if self.fly is None or self.time.month != self.fly_month:
            fly = fly_weights(Y)
            self.fly, self.fly_month = (fly if fly is not None else self.fly), self.time.month
        if self.fly is None:
            return
        legs, sig = self.book.target(raw.index[-1], Y, U, C, bill, self.fly)
        self._execute(legs, D.iloc[-1])
        self.plot("Curve", "2s10s implied, bp", 100 * float(Y[10].iloc[-1] - Y[2].iloc[-1]))
        for k, s in sig.items():
            self.plot("Signals on 2s10s", k, float(s["2s10s"]))

    def _execute(self, legs, dur):
        equity = float(self.portfolio.total_portfolio_value)
        for T in LEGS:
            f = self.futures[T]
            contract = f.mapped
            if contract is None or not self.securities.contains_key(contract) or not f.exchange.exchange_open:
                continue
            sec = self.securities[contract]
            price = float(sec.price)
            if price <= 0:
                continue
            dv01 = price * float(sec.symbol_properties.contract_multiplier) * float(dur[T]) * 1e-4  # dollars per bp, one contract
            want = int(round(float(legs[T]) / 100 * equity / dv01))
            old = self.held.get(T)
            have = int(self.portfolio[old].quantity) if old is not None else 0
            if old is not None and old != contract and have != 0:
                self.market_order(old, -have, tag="roll out")
                have = 0
            small = abs(want - have) <= max(2, 0.05 * abs(want)) and have != 0
            if want != have and not small:
                self.market_order(contract, want - have, tag=f"{T}y DV01 {float(legs[T]):+.3f}%")
            self.held[T] = contract

    def on_order_event(self, event):
        self.report.on_order(event)

    def on_end_of_algorithm(self):
        self.report.finish()


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 08",
       "name": "Yield-curve trading",
       "version": "V2.0",
       "trading": "daily decision at 11:00, 25% trade band",
       "training": "butterfly weights monthly (PCA)",
       "window": "rolling 1,000 days",
       "universe": "4 Treasury futures",
       "data": "US futures, policy rate"}
BACKTEST_START = (2012, 7, 2)
BACKTEST_END = (2025, 12, 31)
INITIAL_CAPITAL = 10_000_000  # DV01 matching needs many contracts
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
SIGNAL = "combo"  # combo | carry | momentum | value | policy
# Fixed settings
HISTORY_START = (2009, 6, 1)  # the futures archive starts in May 2009
STORE_ROWS, MIN_ROWS = 1000, 760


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


def _initialize_constants():
    """Values that need a scientific library or a LEAN class, so they cannot be set while the file is being imported."""
    global ROOTS, STEEP_210, STEEP_530, DAILY_VOL
    ROOTS = {2: Futures.Financials.Y_2_TREASURY_NOTE, 5: Futures.Financials.Y_5_TREASURY_NOTE,
             10: Futures.Financials.Y_10_TREASURY_NOTE, 30: Futures.Financials.Y_30_TREASURY_BOND}
    STEEP_210 = pd.Series({2: 1.0, 5: 0.0, 10: -1.0, 30: 0.0})
    STEEP_530 = pd.Series({2: 0.0, 5: 1.0, 10: 0.0, 30: -1.0})
    DAILY_VOL = 0.10 * 100 / np.sqrt(252)  # 10% a year, in % of capital per day


# ---- G  BOND ARITHMETIC
# Bond arithmetic for Treasury futures: implied yields, durations, DV01 returns and carry.
# leg: approximate maturity (years) of the bond that drives the future. Contracts are quoted on a 6% coupon.
MATURITY = {2: 1.9, 5: 4.4, 10: 6.8, 30: 16.0}
LEGS = [2, 5, 10, 30]
COUPON = 0.06


def bond_price(y, n, c=COUPON):
    """Clean price per 100 of a semi-annual bond."""
    y = np.maximum(y, 1e-6)
    v = (1 + y / 2) ** (-2 * n)
    return 100 * (c / y * (1 - v) + v)


def implied_yield(price, n):
    """Yield at which the 6% notional bond is worth the futures price (bisection on whole arrays)."""
    p = np.asarray(price, float)
    lo, hi = np.full(p.shape, 1e-5), np.full(p.shape, 0.25)
    for _ in range(45):
        mid = (lo + hi) / 2
        rich = bond_price(mid, n) > p
        lo, hi = np.where(rich, mid, lo), np.where(rich, hi, mid)
    return np.where(np.isfinite(p), (lo + hi) / 2, np.nan)


def duration(y, n):
    h = 1e-4
    return -(bond_price(y + h, n) - bond_price(y - h, n)) / (2 * h) / bond_price(y, n)


def curve_tables(raw, change, bill):
    """raw: futures prices. change: daily price change of the contract held (no roll gaps). bill: short rate.

    Returns yields (%), P&L of a long position in bp per unit of DV01, carry plus roll-down (bp a year) and duration.
    """
    Y, U, C, D = (pd.DataFrame(index=raw.index) for _ in range(4))
    prev_y, prev_n = bill, 0.25
    for T in LEGS:
        n = MATURITY[T]
        y = pd.Series(implied_yield(raw[T].values, n), raw.index)
        D[T] = duration(y, n)
        Y[T] = 100 * y
        U[T] = change[T] / (raw[T].shift(1) * D[T].shift(1) * 1e-4)  # futures P&L is already in excess of cash
        slope = (y - prev_y) / (n - prev_n)  # yield lost per year of ageing
        C[T] = ((y - bill) / D[T] + slope) * 1e4
        prev_y, prev_n = y, n
    return Y, U, C, D


def fly_weights(Y, window=756):
    """2s5s10s butterfly that is neutral to the level and slope factors (PCA of yield changes)."""
    d = (Y.diff() * 100).dropna().tail(window)
    if len(d) < 504:
        return None
    _, v = np.linalg.eigh(np.cov(d.values.T))
    v = v[:, ::-1]  # columns: level, slope, curvature, ...
    i2, i5, i10 = (LEGS.index(t) for t in (2, 5, 10))
    try:
        w2, w10 = np.linalg.solve(v[[i2, i10], :2].T, -v[i5, :2])
    except np.linalg.LinAlgError:
        return None
    return pd.Series({2: np.clip(w2, -1.2, 0), 5: 1.0, 10: np.clip(w10, -1.2, 0), 30: 0.0})


# ---- I  SIGNALS AND RISK-TARGETED BOOK
# Carry, momentum, value and policy-cycle signals on three trades, and the risk-targeted book of DV01s.
TRADES = ["2s10s", "5s30s", "fly"]  # long = steepener, steepener, long the belly
MAX_GROSS_DV01, TRADE_BAND = 0.40, 0.25  # % of capital per bp; no-trade zone


class CurveBook:
    def __init__(self, mode="combo"):
        self.mode, self.log = mode, {}  # log: past raw legs, for the volatility target
        self.held = pd.Series(0.0, LEGS)

    def signals(self, Y, U, C, bill, W):
        """Last-day value of each signal for each trade, between -1 and +1."""
        tu = pd.DataFrame({k: U.fillna(0) @ W[k] for k in TRADES})  # P&L in bp per unit of each trade
        tvol = tu.ewm(halflife=42, min_periods=120).std().iloc[-1].clip(lower=0.5)
        out = {}
        carry = pd.Series({k: float(C.iloc[-1] @ W[k]) for k in TRADES})
        out["carry"] = np.tanh(2 * carry / (tvol * np.sqrt(252)))
        out["momentum"] = sum(np.tanh(tu.tail(n).sum() / (tvol * np.sqrt(n))) for n in (21, 63, 126)) / 3
        ty = pd.DataFrame({k: Y @ W[k] for k in TRADES}).tail(756)  # yield of the package at today's weights
        out["value"] = ((ty.iloc[-1] - ty.mean()) / ty.std() / 2).clip(-1, 1)
        ease = float(-np.tanh((bill.iloc[-1] - bill.iloc[-127]) * 1e4 / 75))  # falling short rates favour steepeners
        out["policy"] = pd.Series({"2s10s": ease, "5s30s": ease, "fly": 0.0})
        return out, tvol

    def target(self, day, Y, U, C, bill, fly):
        """DV01 of each leg, in % of capital per basis point."""
        W = {"2s10s": STEEP_210, "5s30s": STEEP_530, "fly": fly}
        sig, tvol = self.signals(Y, U, C, bill, W)
        s = sum(sig.values()) / len(sig) if self.mode == "combo" else sig[self.mode]
        size = s * (DAILY_VOL / tvol) / np.sqrt(len(TRADES))
        legs = sum(W[k] * size[k] for k in TRADES)
        # scale the whole strategy to its volatility target, using only its own past returns
        past = pd.DataFrame(self.log).T.reindex(U.index).shift(1)
        pnl = (past * U).sum(axis=1, min_count=1).dropna()
        if len(pnl) >= 60:
            rv = float(pnl.ewm(halflife=63, min_periods=60).std().iloc[-1])
            if rv > 0:
                scaled = legs * min(DAILY_VOL / rv, 2.5)
            else:
                scaled = legs
        else:
            scaled = legs
        self.log[day] = legs
        for old in list(self.log)[:-400]:
            del self.log[old]
        gross = scaled.abs().sum()
        scaled = scaled * min(1.0, MAX_GROSS_DV01 / gross) if gross > 0 else scaled
        ref = max(scaled.abs().sum(), self.held.abs().sum())
        if (scaled - self.held).abs().sum() > TRADE_BAND * ref:
            self.held = scaled
        return self.held, sig


# ---- K  EXECUTION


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
