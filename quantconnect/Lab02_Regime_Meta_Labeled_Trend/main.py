# LAB 02 - Regime-aware, meta-labeled ensemble of technical indicators on SPY (long / short)
# Source notebook: Regime_Aware_Meta_Labeled_Technical_Ensemble_Claude.ipynb. Data: SPY daily bars only.
from AlgorithmImports import *
import numpy as np
import pandas as pd
from features import build_features, trend_vote
from meta_model import MetaModel, bet_size
from qc_toolkit import PriceStore, Executor

FIELDS = ("open", "high", "low", "close", "volume")


class RegimeMetaLabeledTrend(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2010, 1, 4)
        self.set_end_date(2025, 12, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        self.use_meta = self.get_parameter("use_meta", 1) == 1            # 0 = trade the plain seven-indicator vote
        self.allow_short = self.get_parameter("allow_short", 1) == 1
        self.threshold = self.get_parameter("prob_threshold", 0.50)
        self.target_vol, self.max_leverage, self.turbulence_cut, self.size_step = 0.15, 1.5, 0.50, 0.10

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.store = PriceStore(self, {"SPY": self.spy}, datetime(2003, 1, 1), FIELDS)
        self.executor = Executor(self, min_trade=0.01)
        self.model, self.fit_year, self.raw = MetaModel(), None, {}

        self.train(self.date_rules.month_start(self.spy), self.time_rules.at(6, 0), self.refit)
        self.schedule.on(self.date_rules.every_day(self.spy), self.time_rules.at(8, 0), self.trade)

    def bars(self):
        self.store.update()
        d = pd.DataFrame({f: self.store.data[f]["SPY"] for f in FIELDS}).dropna(subset=["close"])
        d["high"] = d[["open", "high", "low", "close"]].max(axis=1)
        d["low"] = d[["open", "high", "low", "close"]].min(axis=1)
        d["volume"] = d["volume"].where(d["volume"] > 0).ffill().fillna(1.0)
        return d

    def refit(self):
        """Once a year, on finished trades only (expanding window, at least five years)."""
        if self.fit_year == self.time.year:
            return
        d = self.bars()
        f = build_features(d)
        if len(f.dropna()) < 1260:
            return
        self.model.fit(d, f)
        self.fit_year = self.time.year
        self.log(f"meta-model refit on {self.model.n} finished trades")

    def trade(self):
        d = self.bars().tail(1100)                       # enough for a 200-day EMA and weekly indicators to settle
        if len(d) < 600:
            return
        f = build_features(d)
        vol = float(np.log(d["close"]).diff().ewm(span=20).std().iloc[-1] * np.sqrt(252))
        if self.use_meta:
            got = self.model.score(f) if self.model.ready else None
            if got is None:
                return
            side, p, reg = got
            size = bet_size(p) if p > self.threshold else 0.0
            size = round(size / self.size_step) * self.size_step
            raw = side * size * self.target_vol / vol * (1 - self.turbulence_cut * reg[-1])
            self.plot("Meta-label", "P(success)", p)
            self.plot("Regime", "P(turbulent)", float(reg[-1]))
        else:
            raw = float(np.sign(trend_vote(f).iloc[-1])) * self.target_vol / vol
        if not self.allow_short:
            raw = max(raw, 0.0)

        # Strategy-level volatility target, measured on the raw signal's own past returns
        r = d["close"].pct_change()
        past = pd.Series({t: w * r.loc[n] for (t, w), n in zip(self.raw.items(), list(self.raw)[1:] + [d.index[-1]]) if n in r.index}, dtype=float)
        self.raw[d.index[-1]] = raw
        if len(self.raw) > 400:
            self.raw.pop(next(iter(self.raw)))
        realised = float(past.ewm(span=63, min_periods=21).std().iloc[-1] * np.sqrt(252)) if len(past) >= 21 else np.nan
        scale = min(self.target_vol / realised, 10.0) if realised and np.isfinite(realised) else 1.0
        w = float(np.clip(raw * scale, -self.max_leverage, self.max_leverage))
        self.executor.rebalance({self.spy: 0.99 * w}, "meta trend")
        self.plot("Exposure", "SPY weight", w)
