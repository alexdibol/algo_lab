# LAB 13 - Variance risk premium: monthly at-the-money SPY straddles, delta-hedged every day, sided by a volatility forecast
# Source notebook: Lab_13_Volatility_Trading.ipynb. Data: SPY shares, SPY options (real quotes), VIX index.
from AlgorithmImports import *
import numpy as np
from option_tools import bs_delta, by_strike, implied_vol, monthly_expiry, quotes
from qc_toolkit import PriceStore
from vol_models import VolModels


class VolatilityRiskPremium(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2012, 6, 1)
        self.set_end_date(2025, 12, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        # rule = sell when implied > forecast, buy when implied < forecast | short | short_wings | long | scaled
        self.mode = self.get_parameter("mode", "rule")
        self.kind = self.get_parameter("forecast", "har_vix")           # har_vix | boosting | average
        self.band = self.get_parameter("band", 0.05)                    # trade only if implied and forecast differ by 5%
        self.notional = self.get_parameter("notional", 1.0)             # value of the shares controlled / equity
        self.wing_sd, self.hedge_band = 1.5, 0.02

        self.spy = self.add_equity("SPY", Resolution.MINUTE, data_normalization_mode=DataNormalizationMode.RAW).symbol
        vix = self.add_index("VIX", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        start = datetime(2003, 1, 2)
        self.prices = PriceStore(self, {"SPY": self.spy}, start, ("open", "high", "low", "close"), DataNormalizationMode.ADJUSTED)
        self.vix = PriceStore(self, {"VIX": vix}, start)
        self.models, self.last_day, self.plan, self.legs, self.units = VolModels(), None, None, [], 0

        self.train(self.date_rules.month_start(self.spy), self.time_rules.at(6, 0), self.refit)
        every = self.date_rules.every_day(self.spy)
        self.schedule.on(every, self.time_rules.after_market_open(self.spy, 45), self.choose)
        self.schedule.on(every, self.time_rules.before_market_close(self.spy, 30), self.roll)
        self.schedule.on(every, self.time_rules.before_market_close(self.spy, 12), self.hedge)

    # ------------------------------------------------------------ forecast
    def _data(self):
        self.prices.update(); self.vix.update()
        o, h, l, c = (self.prices.frame(f)["SPY"] for f in ("open", "high", "low", "close"))
        return o, h, l, c, self.vix.frame()["VIX"].reindex(c.index).ffill()

    def refit(self):
        self.models.fit(*self._data())

    def _roll_due(self):
        return self.last_day is None or self.time.date() >= self.last_day

    # ------------------------------------------------------------ expiry-day morning: choose strike and side
    def choose(self):
        if not self._roll_due() or not self.models.ready:
            return
        chain = [c for c in self.option_chain(self.spy)]
        expiry = monthly_expiry(chain, self.time)
        if expiry is None:
            return
        q, S = quotes(chain, expiry), float(self.securities[self.spy].price)
        call = by_strike(q, 1, S)
        put = q.get((-1, float(call.strike))) if call is not None else None
        if put is None:
            return
        iv = (float(call.implied_volatility) + float(put.implied_volatility)) / 2
        forecast = self.models.predict(*(x.tail(200) for x in self._data()), self.kind)
        edge = float(np.log(iv / forecast))
        side = {"rule": -1.0 if edge > self.band else (1.0 if edge < -self.band else 0.0), "short": -1.0, "short_wings": -1.0,
                "long": 1.0, "scaled": -min(1.0, 0.15 / forecast)}[self.mode]
        legs = [(call, 1), (put, 1)]
        if self.mode == "short_wings":                                  # long protection 1.5 implied standard deviations away
            w = self.wing_sd * iv * np.sqrt((expiry - self.time).days / 365)
            legs += [(by_strike(q, 1, S * np.exp(w)), -1), (by_strike(q, -1, S * np.exp(-w)), -1)]
        for c, _ in legs:
            self.add_option_contract(c.symbol, Resolution.MINUTE)
        self.plan = dict(expiry=expiry, side=side, legs=[dict(symbol=c.symbol, cp=1 if c.right == OptionRight.CALL else -1,
                                                             strike=float(c.strike), qty=k) for c, k in legs])
        self.log(f"implied {iv:.1%}, forecast {forecast:.1%}, edge {edge:+.2f} -> position {side:+.2f}")
        self.plot("Volatility", "Implied", 100 * iv)
        self.plot("Volatility", "Forecast", 100 * forecast)

    # ------------------------------------------------------------ 30 minutes before the close: close the old straddle, open the new
    def roll(self):
        if self.plan is None or not self._roll_due():
            return
        for leg in self.legs:
            if self.portfolio[leg["symbol"]].invested:
                self.market_order(leg["symbol"], -self.portfolio[leg["symbol"]].quantity, tag="expiry: close")
        self.legs = []
        for leg in self.plan["legs"]:
            s = self.securities[leg["symbol"]]
            if float(s.bid_price) <= 0 or float(s.ask_price) <= 0:
                return                                                  # no quote yet: try again tomorrow
        S = float(self.securities[self.spy].price)
        lots = int(abs(self.plan["side"]) * self.notional * float(self.portfolio.total_portfolio_value) / (100 * S))
        sign = int(np.sign(self.plan["side"]))
        if lots > 0 and sign != 0:
            for leg in sorted(self.plan["legs"], key=lambda x: -sign * x["qty"]):      # buys first
                self.market_order(leg["symbol"], sign * leg["qty"] * lots, tag="straddle" if leg["qty"] > 0 else "wing")
            self.legs = [dict(l, expiry=self.plan["expiry"]) for l in self.plan["legs"]]
        day, hours = self.plan["expiry"], self.securities[self.spy].exchange.hours
        while not hours.is_date_open(day):                              # Saturday dates and holidays
            day -= timedelta(days=1)
        self.last_day, self.plan = day.date(), None

    # ------------------------------------------------------------ daily delta hedge with SPY shares
    def hedge(self):
        S, r = float(self.securities[self.spy].price), float(self.risk_free_interest_rate_model.get_interest_rate(self.time))
        delta, gross = 0.0, 0.0
        for leg in self.legs:
            qty = float(self.portfolio[leg["symbol"]].quantity)         # zero if the option was assigned early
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
