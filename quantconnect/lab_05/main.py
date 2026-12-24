# ==============================================================================
# ALGO TRADING LABS
# Laboratory 05: Commodity regime detector (CIRD)
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: Commodity_Futures_Regime_Detection_Claude.ipynb
# Strategy: a Bayesian filter with the futures curve as prior estimates up, flat and down regimes; the probability gap is the position
# Data: CME, CBOT, NYMEX and COMEX futures from May 2009
# Libraries: listed in section F
# Approximation: 17 of 22 markets: ICE softs and gasoil are left out
# Approximation: typical contract spacing annualises the curve slope, refreshed weekly
# Approximation: 20% no-trade band instead of 10%
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab05CommodityRegimes(QCAlgorithm):

    def initialize(self):
        self.report = LabReport(self)  # the first message says which file is running
        versions = _load_scientific_libraries()
        _initialize_constants()
        self.set_start_date(*BACKTEST_START)
        self.set_end_date(*BACKTEST_END)
        self.set_cash(INITIAL_CAPITAL)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.market_vol = self.get_parameter("market_vol", MARKET_VOL)
        self.scale = self.get_parameter("portfolio_scale", PORTFOLIO_SCALE)
        self.mode = self.get_parameter("signal", SIGNAL)
        self.buffer, self.executor = NO_TRADE_BAND, Executor(self, self.report)

        self.futures, self.detectors, self.slope = {}, {}, {}
        self.mark, self.warm = {}, False  # last (contract, price) seen for each market
        for root in MARKETS:
            f = self.add_future(root, Resolution.HOUR, extended_market_hours=False, data_mapping_mode=DataMappingMode.OPEN_INTEREST,
                                data_normalization_mode=DataNormalizationMode.RAW, contract_depth_offset=0)
            self.futures[root], self.detectors[root] = f, RegimeDetector()
        self.first_history = datetime(*HISTORY_START)
        self.held = {}  # root -> contract currently traded
        self.schedule.on(self.date_rules.every_day(self.futures[Futures.Energy.CRUDE_OIL_WTI].symbol), self.time_rules.at(11, 0), self.trade)
        self.report.ready(self.futures[Futures.Energy.CRUDE_OIL_WTI].symbol, versions)

    # --- history: used once to warm up, then weekly for the curve
    def _closes(self, roots, start, offset, mode):
        """{root: daily closes} of the front (offset 0) or next (offset 1) contract of each continuous future."""
        symbols = {str(self.futures[r].symbol.id): r for r in roots}
        df = self.history([self.futures[r].symbol for r in roots], start, self.time, Resolution.DAILY, contract_depth_offset=offset,
                          data_mapping_mode=DataMappingMode.OPEN_INTEREST, data_normalization_mode=mode)
        out = {}
        if df is None or len(df) == 0 or "close" not in df.columns:
            return out
        close = df["close"]
        level = close.index.names.index("symbol") if "symbol" in close.index.names else -2
        for key, s in close.groupby(level=level):
            root = symbols.get(str(key.id) if hasattr(key, "id") else str(key))
            if root is not None:
                s = pd.Series(s.values, pd.DatetimeIndex(s.index.get_level_values(-1)).normalize())
                out[root] = s.groupby(level=0).last()
        return out

    def _curve(self, front, nxt, root):
        s = (front / nxt.reindex(front.index)).where(lambda x: x > 0)
        return (np.log(s) * 12 / MARKETS[root]).ewm(span=5).mean().ffill()

    def _warm_up_detectors(self):
        raw = self._closes(MARKETS, self.first_history, 0, DataNormalizationMode.RAW)
        adj = self._closes(MARKETS, self.first_history, 0, DataNormalizationMode.BACKWARDS_PANAMA_CANAL)
        nxt = self._closes(MARKETS, self.first_history, 1, DataNormalizationMode.RAW)
        for root in raw:
            if root not in adj or root not in nxt:
                continue
            # dollar profit of the contract held / its price: roll gaps never enter the return
            ret = (adj[root].diff() / raw[root].shift(1)).dropna()
            slope = self._curve(raw[root], nxt[root], root)
            for day, r in ret.items():
                if abs(r) < 0.5:  # drop broken prints
                    self.detectors[root].update(float(r), float(slope.get(day, np.nan)))
            self.slope[root] = float(slope.iloc[-1]) if len(slope) else np.nan
        self.report.note(f"detectors warmed up on {max((d.n for d in self.detectors.values()), default=0)} days")

    def _refresh_curve(self):
        start = self.time - timedelta(days=16)
        front, nxt = (self._closes(MARKETS, start, k, DataNormalizationMode.RAW) for k in (0, 1))
        for root in front:
            if root in nxt and len(front[root]):
                self.slope[root] = float(self._curve(front[root], nxt[root], root).iloc[-1])

    def _learn(self, root):
        """Yesterday-to-today return of ONE contract: the one that was mapped yesterday."""
        contract, before = self.mark.get(root, (None, 0.0))
        now = self.futures[root].mapped
        if contract is not None and before > 0:
            if contract == now:
                price = float(self.securities[contract].price)
            else:  # roll day: ask for the old contract's own price
                h = self.history([contract], timedelta(days=3), Resolution.HOUR)
                price = float(h["close"].iloc[-1]) if h is not None and len(h) and "close" in h.columns else 0.0
            if price > 0 and abs(price / before - 1) < 0.5:
                self.detectors[root].update(price / before - 1, self.slope.get(root, np.nan))
        if now is not None and self.securities.contains_key(now):
            self.mark[root] = (now, float(self.securities[now].price))

    # --- 11:00 New York: trade yesterday's signal, then learn
    def trade(self):
        if self.executor.halted:
            return
        if not self.warm:
            self._warm_up_detectors()
            self.warm = True
        elif self.time.weekday() == 0:
            self._refresh_curve()
        live = [r for r in MARKETS if self.detectors[r].ready]
        signals = {r: self.detectors[r].signal for r in live}
        equity, gross = float(self.portfolio.total_portfolio_value), 0.0
        for root in live:
            f, det = self.futures[root], self.detectors[root]
            contract = f.mapped
            if contract is None or not self.securities.contains_key(contract) or not f.exchange.exchange_open:
                continue
            sec = self.securities[contract]
            price = float(sec.price)
            if price <= 0:
                continue
            signal = {"cird": signals[root], "carry": float(np.sign(np.nan_to_num(self.slope.get(root, 0)))), "long_only": 1.0}[self.mode]
            unit = min(self.market_vol / (det.sigma * np.sqrt(252)), 3.0) * self.scale / len(live)  # full position, share of equity
            notional = price * float(sec.symbol_properties.contract_multiplier) * float(sec.quote_currency.conversion_rate)
            old = self.held.get(root)
            have = int(self.portfolio[old].quantity) if old is not None else 0
            now = have * notional / equity
            want = float(np.clip(now, (signal - self.buffer) * unit, (signal + self.buffer) * unit))  # no-trade band
            qty = have if abs(want - now) < 1e-12 else int(round(want * equity / notional))
            if old is not None and old != contract and have != 0:  # roll to the new mapped contract
                self.market_order(old, -have, tag="roll out")
                have = 0
            if qty != have:
                self.market_order(contract, qty - have, tag=f"{self.mode} {signal:+.2f}")
            self.held[root] = contract
            gross += abs(qty) * notional / equity
        for root in MARKETS:
            self._learn(root)
        if live:
            self.plot("Book", "Gross exposure", gross)
            self.plot("Signals", "Average", float(np.mean(list(signals.values()))))
            self.plot("Signals", "Crude oil", signals.get(Futures.Energy.CRUDE_OIL_WTI, 0.0))

    def on_end_of_algorithm(self):
        self.report.finish("SIGNALS " + ", ".join(f"{r} {self.detectors[r].signal:+.2f}" for r in MARKETS),
                           f"DAYS LEARNED {min(d.n for d in self.detectors.values())} to {max(d.n for d in self.detectors.values())}")

    def on_order_event(self, event):
        self.report.on_order(event)


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 05",
       "name": "Commodity regime detector (CIRD)",
       "version": "V2.0",
       "trading": "daily at 11:00, 20% no-trade band",
       "training": "filter updated daily, nothing refitted",
       "window": "recursive, constant memory",
       "universe": "17 commodity futures",
       "data": "US futures hourly and daily bars"}
BACKTEST_START = (2013, 1, 2)
BACKTEST_END = (2025, 12, 31)
INITIAL_CAPITAL = 10_000_000  # full-size contracts need a large account
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
MARKET_VOL = 0.10  # annual risk of a full position in one market
PORTFOLIO_SCALE = 2.0  # 1 = the notebook's plain average of the markets
SIGNAL = "cird"  # cird | carry | long_only
# Fixed settings
HISTORY_START = (2009, 6, 1)  # the futures archive starts in May 2009
NO_TRADE_BAND = 0.20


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
    global MARKETS, STATES
    # market: typical months between the front and the next liquid contract (used to annualise the slope)
    MARKETS = {
        Futures.Energy.CRUDE_OIL_WTI: 1, Futures.Energy.HEATING_OIL: 1, Futures.Energy.GASOLINE: 1, Futures.Energy.NATURAL_GAS: 1,
        Futures.Metals.GOLD: 2, Futures.Metals.SILVER: 2.4, Futures.Metals.COPPER: 2.4, Futures.Metals.PLATINUM: 3, Futures.Metals.PALLADIUM: 3,
        Futures.Grains.CORN: 2.4, Futures.Grains.WHEAT: 2.4, Futures.Grains.SOYBEANS: 1.7, Futures.Grains.SOYBEAN_MEAL: 1.5,
        Futures.Grains.SOYBEAN_OIL: 1.5, Futures.Meats.LIVE_CATTLE: 2, Futures.Meats.LEAN_HOGS: 1.5, Futures.Meats.FEEDER_CATTLE: 1.5}
    STATES = np.array([-1.0, 0.0, 1.0])


# ---- H  REGIME DETECTOR
# CIRD - Curve-Informed Regime Detector.
#
# Each market is in a hidden up / flat / down regime. Every day a Bayesian filter predicts (the regime may reset)
# and updates (yesterday's return, in volatility units, is evidence). The slope of the futures curve is the prior
# that applies after a reset: backwardation favours 'up', contango favours 'down'.
NU = 5  # Student-t tails
# (drift strength, regime length in days, curve weight): evidence weight.
# Frozen by the notebook on 1991-2009 data with maximum likelihood, never by profit. Eight leading detectors.
ENSEMBLE = {(0.075, 250, 0.0): .169, (0.100, 120, 0.5): .160, (0.075, 250, 0.5): .146, (0.100, 250, 0.0): .141,
            (0.075, 120, 0.5): .111, (0.100, 120, 0.0): .086, (0.100, 250, 0.5): .063, (0.075, 120, 1.0): .035}


class RegimeDetector:
    def __init__(self):
        self.p = {k: np.full(3, 1 / 3) for k in ENSEMBLE}
        self.var, self.n = None, 0
        self.total = sum(ENSEMBLE.values())

    @property
    def sigma(self):
        """Daily volatility: root mean square return, 60-day exponential span."""
        return max(np.sqrt(self.var), 1e-4) if self.var else np.nan

    @property
    def ready(self):
        return self.n >= 300

    def update(self, ret, slope):
        """ret: daily return of the contract actually held. slope: annualised log(front / next), > 0 = backwardation."""
        if not np.isfinite(ret):
            return
        if self.n >= 60:
            z = ret / self.sigma  # yesterday's volatility scales today's move
            carry = float(np.clip(slope / (self.sigma * np.sqrt(252)), -4, 4)) if np.isfinite(slope) else 0.0
            for (delta, days, kappa), p in self.p.items():
                prior = np.exp(carry * STATES * kappa)
                prior /= prior.sum()
                q = (1 - 1 / days) * p + prior / days  # predict
                loglik = -(NU + 1) / 2 * np.log1p((z - STATES * delta) ** 2 / (NU - 2))
                q = q * np.exp(loglik - loglik.max())  # update
                self.p[delta, days, kappa] = q / q.sum()
        a = 2 / 61
        self.var = ret ** 2 if self.var is None else (1 - a) * self.var + a * ret ** 2
        self.n += 1

    @property
    def signal(self):
        """P(up) - P(down), averaged over the ensemble. Between -1 and +1; it is also the position size."""
        return sum(w * (self.p[k][2] - self.p[k][0]) for k, w in ENSEMBLE.items()) / self.total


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

    def note(self, text):
        self.say(text, 3600)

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
