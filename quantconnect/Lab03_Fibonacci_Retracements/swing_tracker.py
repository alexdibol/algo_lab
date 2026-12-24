"""Causal swing detection and retracement levels, updated one finished daily bar at a time.

A pivot counts only after price has reversed K x ATR away from it, so a level is never drawn with hindsight.
direction = +1 trades pullbacks in up-legs; direction = -1 mirrors the prices and trades rallies in down-legs.
"""
import numpy as np


class SwingTracker:
    def __init__(self, direction, k=3.0, ratios=(0.382, 0.5, 0.618), min_impulse_mult=2.0, max_leg_bars=250):
        self.dir, self.k, self.ratios = direction, k, ratios
        self.min_impulse, self.max_leg = min_impulse_mult * k, max_leg_bars
        self.n, self.atr, self.prev_close, self.tr = 0, np.nan, None, []
        self.mode = 0
        self.leg = None                       # active leg: A (start), B (running extreme), age, touched levels

    def update(self, o, h, l, c):
        """Feed one finished bar (raw prices; the mirror is applied here)."""
        if self.dir < 0:
            o, h, l, c = -o, -l, -h, -c
        ready = np.isfinite(self.atr)
        if ready:
            self._zigzag(h, l, self.k * self.atr)
        self._atr(h, l, c)

    def _atr(self, h, l, c):
        tr = h - l if self.prev_close is None else max(h - l, abs(h - self.prev_close), abs(l - self.prev_close))
        self.prev_close, self.n = c, self.n + 1
        if not np.isfinite(self.atr):
            self.tr.append(tr)
            if len(self.tr) == 14:
                self.atr = float(np.mean(self.tr))
        else:
            self.atr += (tr - self.atr) / 14.0            # Wilder smoothing

    def _zigzag(self, h, l, thr):
        confirmed_low = None
        if self.mode == 0:
            if not hasattr(self, "hi"):
                self.hi, self.lo, self.hi_n, self.lo_n, self.since_low = h, l, self.n, self.n, h
                return
            if h > self.hi: self.hi, self.hi_n = h, self.n
            if l < self.lo: self.lo, self.lo_n, self.since_low = l, self.n, h
            self.since_low = max(self.since_low, h)
            if self.hi - self.lo > thr:
                if self.hi_n > self.lo_n:
                    confirmed_low, self.mode = self.lo, 1
                else:
                    self.mode, self.lo, self.since_low = -1, l, h
        elif self.mode == 1:                              # rising leg: wait for a reversal down
            if h > self.hi:
                self.hi = h
            elif l < self.hi - thr:
                self.mode, self.lo, self.since_low = -1, l, h
        else:                                             # falling leg: wait for a reversal up
            if l < self.lo:
                self.lo, self.since_low = l, h
            else:
                self.since_low = max(self.since_low, h)
                if h > self.lo + thr:
                    confirmed_low, self.mode, self.hi = self.lo, 1, h
        # maintain the active leg with this bar
        if self.leg is not None:
            g = self.leg
            g["age"] += 1
            if l < g["A"] or g["age"] > self.max_leg:
                self.leg = None                           # origin broken or leg too old
            elif h > g["B"]:
                g["B"], g["touched"] = h, set()           # new extreme: a new pullback episode begins
        if confirmed_low is not None:
            self.leg = {"A": confirmed_low, "B": max(self.since_low, h), "age": 0, "touched": set()}

    def levels(self):
        """{ratio: real price} of the levels that are still untouched in the current pullback."""
        g = self.leg
        if g is None or not np.isfinite(self.atr) or g["B"] - g["A"] < self.min_impulse * self.atr:
            return {}
        return {r: self.dir * (g["B"] - r * (g["B"] - g["A"])) for r in self.ratios if r not in g["touched"]}

    def mark(self, ratio):
        if self.leg is not None:
            self.leg["touched"].add(ratio)
