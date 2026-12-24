# LAB 01 - AEGIS: regime-aware, machine-learning index allocation (long-only, ten index ETFs)
# Source notebook: AEGIS_Agentic_Index_Strategy.ipynb. Data: US ETFs, VIX index, built-in short rate. All free.
from AlgorithmImports import *
import numpy as np
import pandas as pd
from config import *
from features import asset_features, macro_features, long_panel
from regime import RegimeModel
from alpha_model import AlphaModel
from committee import decide
from optimizer import Allocator, covariance, expected_returns
from qc_toolkit import PriceStore, Executor


class AegisIndexAllocation(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2011, 1, 3)
        self.set_end_date(2025, 12, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        # 5 = weekly, 1 = daily as in the notebook (then use a shorter window: see README, order budget)
        self.every = self.get_parameter("rebalance_days", 5)

        self.symbols = {t: self.add_equity(t, Resolution.DAILY).symbol for t in TICKERS + CREDIT}
        vix = self.add_index("VIX", Resolution.DAILY).symbol
        start = datetime(*HISTORY_START)
        self.prices = PriceStore(self, self.symbols, start, ("open", "high", "low", "close"))
        self.vix = PriceStore(self, {"VIX": vix}, start)
        self.set_benchmark(self.symbols["SPY"])

        self.regime, self.alpha_engine, self.allocator = RegimeModel(), AlphaModel(), Allocator()
        self.executor = Executor(self, min_trade=0.004)
        self.desk, self.desk_month, self.months, self.count, self.equity = None, None, -1, 0, []

        self.train(self.date_rules.month_start("SPY"), self.time_rules.at(6, 0), self.retrain)
        self.schedule.on(self.date_rules.every_day("SPY"), self.time_rules.at(8, 0), self.trade)

    # ---------------------------------------------------------------- data
    def snapshot(self, rows=None):
        self.prices.update(); self.vix.update()
        o, h, l, c = (self.prices.frame(f) for f in ("open", "high", "low", "close"))
        good = c.notna().all(axis=1)
        o, h, l, c = (x[good] if rows is None else x[good].iloc[-rows:] for x in (o, h, l, c))
        vix = self.vix.frame()["VIX"].reindex(c.index).ffill()
        rate = pd.Series([self.risk_free_interest_rate_model.get_interest_rate(d.to_pydatetime()) for d in c.index], c.index)
        macro = macro_features(c, vix, rate)
        return o, h, l, c, macro

    # ---------------------------------------------------------------- learning (runs in QuantConnect's training slot)
    def retrain(self):
        self.months += 1
        need_ml = self.months % RETRAIN_MONTHS == 0 or not self.alpha_engine.ready
        need_hmm = self.months % HMM_REFIT_MONTHS == 0 or self.regime.model is None
        if not (need_ml or need_hmm):
            return
        o, h, l, c, macro = self.snapshot()
        if need_hmm:
            obs = RegimeModel.observations(np.log(c["SPY"]).diff(), macro)
            if len(obs) >= HMM_MIN_OBS:
                self.regime.fit(obs)
        if need_ml:
            feats, _, y = asset_features(o, h, l, c)
            ok = self.alpha_engine.fit(long_panel(feats, macro), y)
            self.log(f"model refit: {ok}, history {len(c)} days")

    # ---------------------------------------------------------------- decision before the open, orders at the open
    def trade(self):
        self.equity.append(float(self.portfolio.total_portfolio_value))
        self.count += 1
        if (self.count - 1) % self.every:
            return
        o, h, l, c, macro = self.snapshot(rows=1100)
        if len(c) < 300:
            return
        obs = RegimeModel.observations(np.log(c["SPY"]).diff(), macro)
        probs = self.regime.filter(obs.tail(504))
        ic = self.alpha_engine.update_ic(c)
        score = None
        if self.alpha_engine.ready:
            feats, _, _ = asset_features(*(x.tail(520) for x in (o, h, l, c)))
            score = self.alpha_engine.predict(long_panel(feats, macro.tail(520), rows=1))
        if self.desk is None or self.time.month != self.desk_month:           # the committee meets once a month
            ret12 = np.log(c.iloc[-1] / c.iloc[-253]).to_dict()
            self.desk = decide(ret12, {} if score is None else score.to_dict(), ic, macro.iloc[-1], probs)
            self.desk_month = self.time.month

        cov, half = covariance(c[TICKERS].pct_change().iloc[1:])
        mu = expected_returns(cov, score, ic, self.desk)
        value = self.equity[-1]
        held = np.array([self.portfolio[self.symbols[t]].holdings_value / value for t in TICKERS], float)
        held = held if held.sum() > 0.05 else np.array([W_REF[t] for t in TICKERS])   # start from the reference book
        drawdown = value / max(self.equity[-DD_WINDOW:]) - 1
        w = self.allocator.solve(mu, half, held, probs, self.desk, drawdown)
        if not self.portfolio.invested or 0.5 * np.abs(w - held).sum() >= NO_TRADE_BAND:
            self.executor.rebalance({self.symbols[t]: 0.99 * x if x > 0.002 else 0.0 for t, x in zip(TICKERS, w)}, "AEGIS")
        self.plot("Regime", "P(stress)", float(probs[-1]))
        self.plot("Skill", "Trailing rank IC", ic)
        self.plot("Weights", "Equity", float(sum(x for t, x in zip(TICKERS, w) if "equity" in UNIVERSE[t])))
