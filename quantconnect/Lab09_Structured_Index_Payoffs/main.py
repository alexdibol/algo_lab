# LAB 09 - Structured payoffs on the S&P 500: each month, hold the option structure that a volatility forecast prefers
# Source notebook: Structured_Products_Index_Options.ipynb. Data: SPY shares, SPY options (real quotes), VIX index.
from AlgorithmImports import *
import numpy as np
from catalogue import MENU, build, certainty_equivalent
from option_tools import monthly_expiry, quotes
from qc_toolkit import PriceStore
from vol_forecast import VolForecaster, features, standard_shocks, target


class StructuredIndexPayoffs(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2012, 6, 1)
        self.set_end_date(2025, 12, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        # auto = the selector; or fix one structure: index | call | put | collar | putspread (to rebuild the notebook's benchmarks)
        fixed = {"index": "Index", "call": "Covered call 30d", "put": "Cash-secured put", "collar": "Collar", "putspread": "Put-spread collar"}
        self.fixed = fixed.get(self.get_parameter("structure", "auto"))
        self.forecaster = self.get_parameter("forecast", "ml")          # ml | vix

        self.spy = self.add_equity("SPY", Resolution.MINUTE, data_normalization_mode=DataNormalizationMode.RAW).symbol
        self.vix = self.add_index("VIX", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        start = datetime(2003, 1, 2)
        self.prices = PriceStore(self, {"SPY": self.spy}, start, ("open", "high", "low", "close"), DataNormalizationMode.ADJUSTED)
        self.vix_store = PriceStore(self, {"VIX": self.vix}, start)
        self.model, self.fit_year = VolForecaster(), None
        self.last_day, self.plan, self.current, self.shares = None, None, None, 0

        self.train(self.date_rules.month_start(self.spy), self.time_rules.at(6, 0), self.refit)
        every = self.date_rules.every_day(self.spy)
        self.schedule.on(every, self.time_rules.after_market_open(self.spy, 45), self.choose)
        self.schedule.on(every, self.time_rules.before_market_close(self.spy, 30), self.roll)
        self.schedule.on(every, self.time_rules.before_market_close(self.spy, 12), self.repair)

    # ------------------------------------------------------------ volatility forecast
    def _data(self):
        self.prices.update(); self.vix_store.update()
        o, h, l, c = (self.prices.frame(f)["SPY"] for f in ("open", "high", "low", "close"))
        return o, h, l, c, self.vix_store.frame()["VIX"].reindex(c.index).ffill()

    def refit(self):
        if self.fit_year == self.time.year:
            return
        o, h, l, c, v = self._data()
        if self.model.fit(features(o, h, l, c, v), target(c)):
            self.fit_year = self.time.year

    # ------------------------------------------------------------ morning of the roll day: pick the next structure
    def _roll_due(self):
        return self.last_day is None or self.time.date() >= self.last_day

    def choose(self):
        if not self._roll_due() or not (self.model.ready or self.fixed):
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
            return
        for leg in best["legs"]:
            self.add_option_contract(leg["symbol"], Resolution.MINUTE)  # subscribed now so that quotes exist at the roll
        best["expiry"] = expiry
        self.plan = best
        self.log(f"forecast vol {sigma:.1%}, VIX {float(v.iloc[-1]):.1f} -> {best['name']} | " + ", ".join(f"{k} {x:+.1%}" for k, x in table.items()))

    # ------------------------------------------------------------ 30 minutes before the close: settle the old, open the new
    def roll(self):
        if self.plan is None or not self._roll_due():
            return
        for leg in (self.current["legs"] if self.current else []):
            if self.portfolio[leg["symbol"]].invested:
                self.market_order(leg["symbol"], -self.portfolio[leg["symbol"]].quantity, tag="roll: close")
        for leg in self.plan["legs"]:
            s = self.securities[leg["symbol"]]
            if float(s.bid_price) <= 0 or float(s.ask_price) <= 0:
                return                                                  # no quote yet: try again tomorrow
        S = float(self.securities[self.spy].price)
        lots = int(float(self.portfolio.total_portfolio_value) / (100 * S))      # one unit of index per unit of wealth
        self.shares = 100 * lots * self.plan["idx"]
        self._set_shares("roll: index leg")
        for leg in sorted(self.plan["legs"], key=lambda x: -x["qty"]):  # buy protection before selling options
            self.market_order(leg["symbol"], leg["qty"] * lots, tag=f"{self.plan['name']} K={leg['strike']:.0f}")
        self.current, self.plan = self.plan, None
        day, hours = self.current["expiry"], self.securities[self.spy].exchange.hours
        while not hours.is_date_open(day):                              # Saturday dates and holidays
            day -= timedelta(days=1)
        self.last_day = day.date()
        self.plot("Structure", "Menu number", list(MENU).index(self.current["name"]))

    def _set_shares(self, tag):
        move = int(self.shares - self.portfolio[self.spy].quantity)
        if move != 0:
            self.market_order(self.spy, move, tag=tag)

    def repair(self):
        """American options can be assigned early; restore the intended share position if that happens."""
        if self.current is not None:
            self._set_shares("repair after assignment")
