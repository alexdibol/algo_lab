# LAB 05 - Curve-Informed Regime Detector on 17 commodity futures
# Source notebook: Commodity_Futures_Regime_Detection_Claude.ipynb. Data: US futures (CME, CBOT, NYMEX, COMEX).
from AlgorithmImports import *
import numpy as np
import pandas as pd
from detector import RegimeDetector

# market: typical months between the front and the next liquid contract (used to annualise the slope)
MARKETS = {
    Futures.Energy.CRUDE_OIL_WTI: 1, Futures.Energy.HEATING_OIL: 1, Futures.Energy.GASOLINE: 1, Futures.Energy.NATURAL_GAS: 1,
    Futures.Metals.GOLD: 2, Futures.Metals.SILVER: 2.4, Futures.Metals.COPPER: 2.4, Futures.Metals.PLATINUM: 3, Futures.Metals.PALLADIUM: 3,
    Futures.Grains.CORN: 2.4, Futures.Grains.WHEAT: 2.4, Futures.Grains.SOYBEANS: 1.7, Futures.Grains.SOYBEAN_MEAL: 1.5,
    Futures.Grains.SOYBEAN_OIL: 1.5, Futures.Meats.LIVE_CATTLE: 2, Futures.Meats.LEAN_HOGS: 1.5, Futures.Meats.FEEDER_CATTLE: 1.5}


class CommodityRegimeDetector(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2013, 1, 2)
        self.set_end_date(2025, 12, 31)
        self.set_cash(10_000_000)                                      # full-size contracts need a large account
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.market_vol = self.get_parameter("market_vol", 0.10)       # annual risk of a full position in one market
        self.scale = self.get_parameter("portfolio_scale", 2.0)        # 1 = the notebook's plain average of the markets
        self.mode = self.get_parameter("signal", "cird")               # cird | carry | long_only
        self.buffer, self.max_orders = 0.20, 9500                      # the notebook uses a 10% band; 20% saves orders

        self.futures, self.detectors, self.slope = {}, {}, {}
        self.mark, self.warm = {}, False                               # last (contract, price) seen for each market
        for root in MARKETS:
            f = self.add_future(root, Resolution.HOUR, extended_market_hours=False, data_mapping_mode=DataMappingMode.OPEN_INTEREST,
                                data_normalization_mode=DataNormalizationMode.RAW, contract_depth_offset=0)
            self.futures[root], self.detectors[root] = f, RegimeDetector()
        self.first_history = datetime(2009, 6, 1)                      # the futures archive starts in May 2009
        self.held = {}                                                 # root -> contract currently traded
        self.schedule.on(self.date_rules.every_day(self.futures[Futures.Energy.CRUDE_OIL_WTI].symbol), self.time_rules.at(11, 0), self.trade)

    # ------------------------------------------------------------ history: used once to warm up, then weekly for the curve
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
                if abs(r) < 0.5:                                       # drop broken prints
                    self.detectors[root].update(float(r), float(slope.get(day, np.nan)))
            self.slope[root] = float(slope.iloc[-1]) if len(slope) else np.nan
        self.log(f"detectors warmed up on {max((d.n for d in self.detectors.values()), default=0)} days")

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
            else:                                                      # roll day: ask for the old contract's own price
                h = self.history([contract], timedelta(days=3), Resolution.HOUR)
                price = float(h["close"].iloc[-1]) if h is not None and len(h) and "close" in h.columns else 0.0
            if price > 0 and abs(price / before - 1) < 0.5:
                self.detectors[root].update(price / before - 1, self.slope.get(root, np.nan))
        if now is not None and self.securities.contains_key(now):
            self.mark[root] = (now, float(self.securities[now].price))

    # ------------------------------------------------------------ 11:00 New York: trade yesterday's signal, then learn
    def trade(self):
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
            unit = min(self.market_vol / (det.sigma * np.sqrt(252)), 3.0) * self.scale / len(live)       # full position, share of equity
            notional = price * float(sec.symbol_properties.contract_multiplier) * float(sec.quote_currency.conversion_rate)
            old = self.held.get(root)
            have = int(self.portfolio[old].quantity) if old is not None else 0
            now = have * notional / equity
            want = float(np.clip(now, (signal - self.buffer) * unit, (signal + self.buffer) * unit))       # no-trade band
            qty = have if abs(want - now) < 1e-12 else int(round(want * equity / notional))
            if old is not None and old != contract and have != 0:      # roll to the new mapped contract
                self.market_order(old, -have, tag="roll out")
                have = 0
            if qty != have and (self.transactions.orders_count < self.max_orders or qty == 0):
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
        for r in MARKETS:
            self.log(f"{r}: signal {self.detectors[r].signal:+.2f}, days {self.detectors[r].n}")
