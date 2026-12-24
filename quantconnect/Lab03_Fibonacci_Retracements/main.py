# LAB 03 - Fibonacci retracement limit orders, with a built-in placebo test
# Source notebook: Fibonacci_Retracements_Study.ipynb. Data: hourly and daily bars of liquid US-listed ETFs.
from AlgorithmImports import *
import numpy as np
from swing_tracker import SwingTracker
from qc_toolkit import PriceStore

# One liquid ETF for each market family studied in the notebook (indices, sectors, bonds, commodities, currencies)
UNIVERSE = ["SPY", "QQQ", "IWM", "EEM", "EWJ", "EWW", "XLE", "XLF", "TLT", "GLD", "USO", "FXE"]
LEVEL_SETS = {"fib": (0.382, 0.500, 0.618), "placebo_low": (0.34, 0.46, 0.58), "placebo_high": (0.42, 0.54, 0.66)}


class FibonacciRetracements(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2012, 1, 3)
        self.set_end_date(2025, 12, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        # Run the same backtest with level_set = placebo_low / placebo_high: a real Fibonacci effect must beat both
        self.ratios = LEVEL_SETS[self.get_parameter("level_set", "fib")]
        self.swing_k = self.get_parameter("swing_atr", 3.0)            # swing size in ATRs (2, 3 or 5 in the notebook)
        self.risk = self.get_parameter("risk_per_trade", 0.0025)       # equity lost if one stop is hit
        self.horizon, self.max_gross, self.max_orders = 20, 1.8, 9300

        self.symbols = {t: self.add_equity(t, Resolution.HOUR).symbol for t in UNIVERSE}
        self.set_benchmark(self.symbols["SPY"])
        self.store = PriceStore(self, self.symbols, datetime(2009, 1, 2), ("open", "high", "low", "close"))
        self.trackers = {(t, d): SwingTracker(d, self.swing_k, self.ratios) for t in UNIVERSE for d in (1, -1)}
        self.fed = {}                                                  # last bar given to each tracker
        self.entries, self.trades, self.exits = {}, {}, {}             # resting entries, open trades, target order ids
        self.wins = self.losses = 0
        self.schedule.on(self.date_rules.every_day(self.symbols["SPY"]), self.time_rules.at(8, 0), self.plan)

    # ------------------------------------------------------------ every morning: refresh swings and resting orders
    def plan(self):
        self.store.update()
        o, h, l, c = (self.store.data[f] for f in ("open", "high", "low", "close"))
        for t in UNIVERSE:
            if t not in c.columns:
                continue
            last = self.fed.get(t)
            days = c.index if last is None else c.index[c.index > last]
            for d in days:
                bar = (o.at[d, t], h.at[d, t], l.at[d, t], c.at[d, t])
                if np.isfinite(bar).all():
                    self.trackers[t, 1].update(*bar)
                    self.trackers[t, -1].update(*bar)
                self.fed[t] = d
            for d in (1, -1):
                self._refresh_entries(t, d, float(c[t].dropna().iloc[-1]))
        for key, tr in list(self.trades.items()):                      # time exit after 20 sessions
            tr["age"] += 1
            if tr["age"] > self.horizon:
                self._close(key, "time exit")
        self.plot("Trades", "Open trades", len(self.trades))

    def _refresh_entries(self, t, d, close):
        tk = self.trackers[t, d]
        levels = tk.levels()
        for r in self.ratios:
            key, level = (t, d, r), levels.get(r)
            ticket = self.entries.get(key)
            # an order rests in the market only when the level is within reach; moving it does not use the order budget
            near = level is not None and 0 <= d * (close - level) < 1.0 * tk.atr
            if ticket is not None:
                if level is None or d * (close - level) > 3.0 * tk.atr or key in self.trades:
                    ticket.cancel("level gone")
                    self.entries.pop(key, None)
                else:
                    fields = UpdateOrderFields()
                    fields.limit_price = round(level, 2)
                    ticket.update(fields)
            elif near and key not in self.trades and self._has_room():
                qty = int(self.risk * float(self.portfolio.total_portfolio_value) / tk.atr)
                if qty > 0:
                    self.entries[key] = self.limit_order(self.symbols[t], d * qty, round(level, 2), tag=f"{t} {d:+d} {r}")

    def _has_room(self):
        gross = float(self.portfolio.total_absolute_holdings_cost) / float(self.portfolio.total_portfolio_value)
        return gross < self.max_gross and self.transactions.orders_count < self.max_orders

    # ------------------------------------------------------------ fills
    def on_order_event(self, event):
        if event.status != OrderStatus.FILLED:
            return
        for key, ticket in list(self.entries.items()):
            if ticket.order_id == event.order_id:
                t, d, r = key
                tk = self.trackers[t, d]
                tk.mark(r)                                             # only the first touch of a level counts
                price, unit = float(event.fill_price), tk.atr
                del self.entries[key]
                target = self.limit_order(event.symbol, -event.fill_quantity, round(price + d * unit, 2), tag="target +1 ATR")
                self.trades[key] = dict(qty=float(event.fill_quantity), stop=price - d * unit, age=0, target=target)
                self.exits[target.order_id] = key
                return
        if event.order_id in self.exits:
            key = self.exits.pop(event.order_id)
            if self.trades.pop(key, None):
                self.wins += 1

    # ------------------------------------------------------------ stops are watched on every hourly bar
    def on_data(self, data):
        for key, tr in list(self.trades.items()):
            t, d, _ = key
            bar = data.bars.get(self.symbols[t])
            if bar is None:
                continue
            if (d > 0 and float(bar.low) <= tr["stop"]) or (d < 0 and float(bar.high) >= tr["stop"]):
                self._close(key, "stop -1 ATR")
                self.losses += 1

    def _close(self, key, tag):
        tr = self.trades.pop(key)
        self.exits.pop(tr["target"].order_id, None)
        tr["target"].cancel(tag)
        symbol = self.symbols[key[0]]
        if self.securities[symbol].exchange.exchange_open:
            self.market_order(symbol, -tr["qty"], tag=tag)
        else:
            self.market_on_open_order(symbol, -tr["qty"], tag=tag)

    def on_end_of_algorithm(self):
        n = self.wins + self.losses
        self.set_summary_statistic("Target hit rate", f"{self.wins / n:.1%}" if n else "n/a")
        self.log(f"targets {self.wins}, stops {self.losses}, level set {self.ratios}")
