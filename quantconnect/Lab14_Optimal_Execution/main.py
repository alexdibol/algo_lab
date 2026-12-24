# LAB 14 - Optimal execution: an Almgren-Chriss schedule traded for real, four rival schedules scored in its shadow
# Source notebook: Lab_14_Market_Microstructure_and_Execution.ipynb. Data: minute trades and minute bid/ask quotes.
from AlgorithmImports import *
import numpy as np
from impact_model import BUCKET, ImpactState, MarketMemory
from schedules import Schedule

POLICIES = ["ac", "twap", "vwap", "vwap_adaptive", "pov"]


class ImpactSlippage:
    """Charges LEAN's fills with the same price-impact estimate that the schedules are scored with."""

    def __init__(self):
        self.next_cost = 0.0

    def get_slippage_approximation(self, asset, order):
        return self.next_cost


class OptimalExecution(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2023, 1, 3)
        self.set_end_date(2024, 6, 28)                                  # 24 child orders a day: about 370 days fit the order budget
        self.set_cash(400_000_000)                                      # an institutional parent order
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        ticker = self.get_parameter("ticker", "AAPL")
        self.policy = self.get_parameter("policy", "ac")                # the schedule that is really traded
        self.participation = self.get_parameter("participation", 0.10)  # parent size / volume expected in the window
        self.urgency = self.get_parameter("urgency", 1.5)
        self.start_min, self.T = 90, 24                                 # 11:00 to 13:00 New York, five-minute children

        equity = self.add_equity(ticker, Resolution.MINUTE, data_normalization_mode=DataNormalizationMode.RAW)
        self.stock, self.slippage = equity.symbol, ImpactSlippage()
        equity.set_slippage_model(self.slippage)
        self.set_benchmark(self.stock)
        self.memory, self.job, self.side = MarketMemory(), None, 1
        self.results = {p: [] for p in POLICIES}
        self.real = []
        self.schedule.on(self.date_rules.every_day(self.stock), self.time_rules.before_market_close(self.stock, 1), self.end_day)

    def on_data(self, data):
        bar = data.bars.get(self.stock)
        if bar is None:
            return
        minute = (self.time.hour * 60 + self.time.minute) - 570          # minutes since 09:30 at the end of this bar
        if minute < 1 or minute > 390:
            return
        quote = data.quote_bars.get(self.stock)
        spread = float(quote.ask.close) - float(quote.bid.close) if quote is not None and quote.ask is not None and quote.bid is not None else 0.01
        self.memory.add_minute(minute, float(bar.close), float(bar.volume), max(spread, 0.0))
        k, off = divmod(minute - self.start_min, BUCKET)
        if off != 0:
            return
        if k == 0 and self.memory.ready and self.job is None:
            self._arrive(float(bar.close))
        if self.job is not None and 0 <= k < self.T:
            self._slice(k, float(bar.close), max(spread, 0.0))
        elif self.job is not None and k == self.T:
            self._score()

    # ------------------------------------------------------------ the parent order reaches the desk at 11:00
    def _arrive(self, price):
        par = self.memory.calibrate()
        a = self.start_min // BUCKET
        shape, seen = par["profile"], self.memory.vol[:a]
        expected = shape[a:a + self.T] * seen.sum() / max(shape[:a].sum(), 1.0)          # today's volume so far scales the forecast
        X = int(self.participation * expected.sum() / 100) * 100
        X = min(X, int(0.9 * float(self.portfolio.total_portfolio_value) / price))
        if self.side < 0:
            X = int(self.portfolio[self.stock].quantity)                                 # sell what was bought the day before
        if X < 100:
            self.side = 1
            return
        self.job = dict(price=price, X=X, par=par, a=a, sent=0, cash=0.0, real_shares=0,
                        plans={p: Schedule(p, X, expected, self.urgency) for p in POLICIES},
                        impact={p: ImpactState(par["lam"]) for p in POLICIES}, cost={p: 0.0 for p in POLICIES})

    def _slice(self, k, mid, spread):
        """Every schedule trades on the same price path and pays half-spread plus the impact of its own flow."""
        j, a = self.job, self.job["a"]
        seen, expected = self.memory.vol[:a + k], j["par"]["profile"][:a + k]
        for p in POLICIES:
            n = j["plans"][p].child(k, seen, expected)
            extra = j["impact"][p].charge(n)
            j["cost"][p] += n * (self.side * (mid - j["price"]) + spread / 2 + extra)
            if p == self.policy:
                shares = int(round(n)) if k < self.T - 1 else j["X"] - j["sent"]
                shares = min(shares, j["X"] - j["sent"])
                if shares > 0:
                    self.slippage.next_cost = float(extra)
                    j["sent"] += shares
                    self.market_order(self.stock, self.side * shares, tag=f"{p} {k + 1}/{self.T}")

    def on_order_event(self, event):
        if event.status == OrderStatus.FILLED and self.job is not None:
            self.job["cash"] += float(event.fill_price) * abs(float(event.fill_quantity))
            self.job["real_shares"] += abs(float(event.fill_quantity))

    # ------------------------------------------------------------ 13:00: implementation shortfall in basis points
    def _score(self):
        j, base = self.job, self.job["X"] * self.job["price"]
        for p in POLICIES:
            self.results[p].append(1e4 * j["cost"][p] / base)
        if j["real_shares"] > 0:
            self.real.append(1e4 * self.side * (j["cash"] / j["real_shares"] / j["price"] - 1))
            self.plot("Shortfall, bps", "Traded order", self.real[-1])
        for p in POLICIES:
            self.plot("Average shortfall, bps", p, float(np.mean(self.results[p])))
        self.side, self.job = -self.side, None

    def end_day(self):
        self.memory.end_day()
        self.job = None

    def on_end_of_algorithm(self):
        for p in POLICIES:
            r = np.array(self.results[p])
            if len(r):
                worst = r[r >= np.quantile(r, .95)].mean()
                self.set_summary_statistic(f"{p} mean / risk bps", f"{r.mean():.2f} / {r.std():.2f}")
                self.log(f"{p:14s} mean {r.mean():6.2f} bps | sd {r.std():6.2f} | worst 5% {worst:6.2f} | orders {len(r)}")
        if self.real:
            self.log(f"LEAN fills ({self.policy}) mean {np.mean(self.real):.2f} bps | sd {np.std(self.real):.2f}")
