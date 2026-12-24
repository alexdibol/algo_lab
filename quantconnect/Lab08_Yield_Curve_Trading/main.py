# LAB 08 - Yield curve trading: steepeners and a factor-neutral butterfly from Treasury futures
# Source notebook: Yield_Curve_Trading.ipynb. Data: ZT, ZF, ZN and ZB futures plus LEAN's built-in policy rate.
from AlgorithmImports import *
import numpy as np
import pandas as pd
from curve_math import LEGS, curve_tables, fly_weights
from curve_signals import CurveBook

ROOTS = {2: Futures.Financials.Y_2_TREASURY_NOTE, 5: Futures.Financials.Y_5_TREASURY_NOTE,
         10: Futures.Financials.Y_10_TREASURY_NOTE, 30: Futures.Financials.Y_30_TREASURY_BOND}


class YieldCurveTrading(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2012, 7, 2)
        self.set_end_date(2025, 12, 31)
        self.set_cash(10_000_000)                                      # DV01 matching needs many contracts
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.book = CurveBook(self.get_parameter("signal", "combo"))   # combo | carry | momentum | value | policy
        self.max_orders = 9500
        self.futures = {T: self.add_future(r, Resolution.HOUR, extended_market_hours=False, data_mapping_mode=DataMappingMode.OPEN_INTEREST,
                                           data_normalization_mode=DataNormalizationMode.RAW, contract_depth_offset=0) for T, r in ROOTS.items()}
        self.raw, self.change, self.held = pd.DataFrame(), pd.DataFrame(), {}
        self.fly, self.fly_month = None, None
        self.schedule.on(self.date_rules.every_day(self.futures[10].symbol), self.time_rules.at(11, 0), self.trade)

    # ------------------------------------------------------------ data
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
        start = datetime(2009, 6, 1) if self.raw.empty else self.raw.index[-1] - timedelta(days=12)
        raw = self._closes(start, DataNormalizationMode.RAW)
        adj = self._closes(start, DataNormalizationMode.BACKWARDS_PANAMA_CANAL)     # shifts, so daily differences stay true
        if len(raw) < 2 or len(adj) < 2:
            return False
        change = adj.reindex(raw.index).diff()
        if self.raw.empty:
            self.raw, self.change = raw, change
            return True
        new = raw.index > self.raw.index[-1]
        self.raw = pd.concat([self.raw, raw[new]]).iloc[-1000:]
        self.change = pd.concat([self.change, change[new]]).iloc[-1000:]
        return bool(new.any())

    def _bill(self, index):
        """Three-month rate proxy. LEAN ships the Fed's primary credit rate, which sat about 0.75 points above bills until
        March 2020 and about 0.15 points above them since."""
        r = []
        for d in index:
            gap = 0.0075 if d < pd.Timestamp(2020, 3, 16) else 0.0015
            r.append(max(float(self.risk_free_interest_rate_model.get_interest_rate(d.to_pydatetime())) - gap, 0.0001))
        return pd.Series(r, index)

    # ------------------------------------------------------------ yesterday's closes decide, 11:00 New York trades
    def trade(self):
        if not self._update():
            return
        raw = self.raw.ffill(limit=3).dropna()
        if len(raw) < 760:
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
            dv01 = price * float(sec.symbol_properties.contract_multiplier) * float(dur[T]) * 1e-4      # dollars per bp, one contract
            want = int(round(float(legs[T]) / 100 * equity / dv01))
            old = self.held.get(T)
            have = int(self.portfolio[old].quantity) if old is not None else 0
            if old is not None and old != contract and have != 0:
                self.market_order(old, -have, tag="roll out")
                have = 0
            small = abs(want - have) <= max(2, 0.05 * abs(want)) and have != 0
            if want != have and not small and self.transactions.orders_count < self.max_orders:
                self.market_order(contract, want - have, tag=f"{T}y DV01 {float(legs[T]):+.3f}%")
            self.held[T] = contract
