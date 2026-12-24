"""Carry, momentum, value and policy-cycle signals on three trades, and the risk-targeted book of DV01s."""
import numpy as np
import pandas as pd
from curve_math import LEGS

TRADES = ["2s10s", "5s30s", "fly"]                                        # long = steepener, steepener, long the belly
STEEP_210 = pd.Series({2: 1.0, 5: 0.0, 10: -1.0, 30: 0.0})
STEEP_530 = pd.Series({2: 0.0, 5: 1.0, 10: 0.0, 30: -1.0})
DAILY_VOL = 0.10 * 100 / np.sqrt(252)                                     # 10% a year, in % of capital per day
MAX_GROSS_DV01, TRADE_BAND = 0.40, 0.25                                   # % of capital per bp; no-trade zone


class CurveBook:
    def __init__(self, mode="combo"):
        self.mode, self.log = mode, {}                                    # log: past raw legs, for the volatility target
        self.held = pd.Series(0.0, LEGS)

    def signals(self, Y, U, C, bill, W):
        """Last-day value of each signal for each trade, between -1 and +1."""
        tu = pd.DataFrame({k: U.fillna(0) @ W[k] for k in TRADES})        # P&L in bp per unit of each trade
        tvol = tu.ewm(halflife=42, min_periods=120).std().iloc[-1].clip(lower=0.5)
        out = {}
        carry = pd.Series({k: float(C.iloc[-1] @ W[k]) for k in TRADES})
        out["carry"] = np.tanh(2 * carry / (tvol * np.sqrt(252)))
        out["momentum"] = sum(np.tanh(tu.tail(n).sum() / (tvol * np.sqrt(n))) for n in (21, 63, 126)) / 3
        ty = pd.DataFrame({k: Y @ W[k] for k in TRADES}).tail(756)        # yield of the package at today's weights
        out["value"] = ((ty.iloc[-1] - ty.mean()) / ty.std() / 2).clip(-1, 1)
        ease = float(-np.tanh((bill.iloc[-1] - bill.iloc[-127]) * 1e4 / 75))     # falling short rates favour steepeners
        out["policy"] = pd.Series({"2s10s": ease, "5s30s": ease, "fly": 0.0})
        return out, tvol

    def target(self, day, Y, U, C, bill, fly):
        """DV01 of each leg, in % of capital per basis point."""
        W = {"2s10s": STEEP_210, "5s30s": STEEP_530, "fly": fly}
        sig, tvol = self.signals(Y, U, C, bill, W)
        s = sum(sig.values()) / len(sig) if self.mode == "combo" else sig[self.mode]
        size = s * (DAILY_VOL / tvol) / np.sqrt(len(TRADES))
        legs = sum(W[k] * size[k] for k in TRADES)
        # scale the whole strategy to its volatility target, using only its own past returns
        past = pd.DataFrame(self.log).T.reindex(U.index).shift(1)
        pnl = (past * U).sum(axis=1, min_count=1).dropna()
        if len(pnl) >= 60:
            rv = float(pnl.ewm(halflife=63, min_periods=60).std().iloc[-1])
            if rv > 0:
                scaled = legs * min(DAILY_VOL / rv, 2.5)
            else:
                scaled = legs
        else:
            scaled = legs
        self.log[day] = legs
        for old in list(self.log)[:-400]:
            del self.log[old]
        gross = scaled.abs().sum()
        scaled = scaled * min(1.0, MAX_GROSS_DV01 / gross) if gross > 0 else scaled
        ref = max(scaled.abs().sum(), self.held.abs().sum())
        if (scaled - self.held).abs().sum() > TRADE_BAND * ref:
            self.held = scaled
        return self.held, sig
