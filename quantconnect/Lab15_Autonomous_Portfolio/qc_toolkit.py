"""Shared helpers used by every bundle of the Algo Lab QuantConnect collection.

PriceStore   - keeps a growing table of DAILY bars that only ever contains finished days.
Executor     - turns target weights into Market-On-Open orders and protects the order budget.

Why an order budget? Free QuantConnect accounts stop a backtest at 10,000 orders. The Executor
skips dust trades and, near the limit, closes the whole book once and stops trading. Closing only
some positions would leave hedged strategies exposed.
"""
from AlgorithmImports import *
import numpy as np
import pandas as pd


def sid(symbol):
    """Stable text key of a Symbol (works with every pandas/LEAN index style)."""
    return str(symbol.id)


def daily_history(algo, symbols, start, end=None, fields=("close",), mode=None, chunk=100):
    """{field: DataFrame(date x sid)} of finished daily bars between start and end (default: now)."""
    end = end or algo.time
    kw = {} if mode is None else {"data_normalization_mode": mode}
    parts = {f: [] for f in fields}
    symbols = list(symbols)
    for i in range(0, len(symbols), chunk):
        df = algo.history(symbols[i:i + chunk], start, end, Resolution.DAILY, **kw)
        if df is None or len(df) == 0:
            continue
        for f in fields:
            if f not in df.columns:
                continue
            wide = df[f].unstack(level=0)
            wide.columns = [sid(c) if hasattr(c, "id") else str(c) for c in wide.columns]
            wide.index = pd.DatetimeIndex(wide.index).normalize()
            parts[f].append(wide.groupby(level=0).last())
    return {f: (pd.concat(p, axis=1).sort_index() if p else pd.DataFrame()) for f, p in parts.items()}


class PriceStore:
    """Daily bars for a set of named symbols. update() appends new days; add() brings in new names."""

    def __init__(self, algo, named, start, fields=("close",), mode=None):
        self.algo, self.named, self.start = algo, dict(named), start
        self.fields, self.mode = tuple(fields), mode
        self.data = {f: pd.DataFrame() for f in self.fields}

    def _fetch(self, names, start):
        key = {sid(self.named[n]): n for n in names}
        raw = daily_history(self.algo, [self.named[n] for n in names], start, fields=self.fields, mode=self.mode)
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
        """Append the bars that finished since the last call. Returns True when a new day arrived."""
        base = self.data[self.fields[0]]
        if base.empty:
            self.data = self._fetch(list(self.named), self.start)
            return not self.data[self.fields[0]].empty
        last = base.index[-1]
        got = self._fetch(list(self.named), last - timedelta(days=6))
        ref = got[self.fields[0]]
        if ref.empty:
            return False
        # Adjusted prices are re-based when a dividend or split is applied (live trading): reload then.
        if last in ref.index:
            both = pd.concat([base.loc[last], ref.loc[last]], axis=1).dropna()
            if len(both) and ((both.iloc[:, 0] / both.iloc[:, 1] - 1).abs() > 0.0005).any():
                self.data = self._fetch(list(self.named), self.start)
                return True
        for f in self.fields:
            fresh = got[f][got[f].index > last]
            if len(fresh):
                self.data[f] = pd.concat([self.data[f], fresh])
        return self.data[self.fields[0]].index[-1] > last

    def frame(self, field="close", ffill=5):
        d = self.data[field]
        return d.ffill(limit=ffill) if ffill else d

    def trim(self, rows):
        for f in self.fields:
            self.data[f] = self.data[f].iloc[-rows:]


class Executor:
    """Weights -> Market-On-Open orders, inside the free-tier order budget."""

    def __init__(self, algo, max_orders=9500, min_trade=0.002):
        self.algo, self.max_orders, self.min_trade = algo, max_orders, min_trade
        self.stopped = False

    @property
    def halted(self):
        """True once the order budget is used up. The first time, every position is closed together."""
        if self.stopped:
            return True
        if self.algo.live_mode or self.algo.transactions.orders_count < self.max_orders:
            return False
        self.stopped = True
        self.algo.log("ORDER BUDGET reached: book closed, trading stopped. Shorten the backtest window.")
        self.algo.liquidate(tag="order budget")
        return True

    def send(self, symbol, quantity, tag=""):
        quantity = int(quantity)
        if quantity == 0:
            return None
        if self.stopped:
            return None
        return self.algo.market_on_open_order(symbol, quantity, tag=tag)

    def rebalance(self, targets, tag="", close_missing=True, scope=None):
        """targets: {Symbol: weight}. scope limits which holdings may be closed when missing."""
        algo, equity = self.algo, float(self.algo.portfolio.total_portfolio_value)
        plan = dict(targets)
        if self.halted:
            return 0
        if close_missing:
            for h in algo.portfolio.values():
                if h.invested and h.symbol not in plan and (scope is None or h.symbol in scope):
                    plan[h.symbol] = 0.0
        trades = []
        for symbol, w in plan.items():
            if not algo.securities.contains_key(symbol):
                continue
            price = float(algo.securities[symbol].price)
            if price <= 0 or not np.isfinite(w):
                continue
            held = float(algo.portfolio[symbol].quantity)
            want = int(w * equity / price)
            move = want - held
            closing = want == 0 and held != 0
            if move == 0 or (abs(move) * price < self.min_trade * equity and not closing):
                continue
            trades.append((move * price, symbol, move))
        for _, symbol, move in sorted(trades, key=lambda t: t[0]):      # sales first, then purchases
            self.send(symbol, move, tag)
        return len(trades)
