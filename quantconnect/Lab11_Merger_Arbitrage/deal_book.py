"""Deal terms as they were known on each day, and the arithmetic of a merger spread."""
import numpy as np
import pandas as pd
from deals import DEALS_RAW

COLS = ["ticker", "target", "acquirer", "acq", "announced", "cash", "ratio", "flags", "outcome", "resolved", "revisions", "guidance"]


class Deal:
    def __init__(self, line):
        d = dict(zip(COLS, line.split("|")))
        self.ticker, self.name, self.acq, self.flags = d["ticker"], f"{d['ticker']}/{d['acquirer'].split()[0]}", d["acq"], d["flags"]
        self.announced = pd.Timestamp(d["announced"])
        self.terms = [(self.announced, float(d["cash"]), float(d["ratio"]))]
        for r in filter(None, d["revisions"].split(";")):
            when, cash, ratio = r.split(":")
            self.terms.append((pd.Timestamp(when), float(cash), float(ratio)))
        self._outcome, self._resolved = d["outcome"], pd.Timestamp(d["resolved"]) if d["resolved"] else pd.NaT
        self.is_cash = all(t[2] == 0 for t in self.terms)
        self.symbol = self.acq_symbol = self.unaffected = None         # filled when the deal is announced
        self.closes_seen = 0

    def offer(self, today):
        """Cash and exchange ratio in force before today's open."""
        known = [t for t in self.terms if t[0] < today]
        return known[-1][1], known[-1][2]

    def status(self, today):
        """'live' until the resolution has become public; only then the outcome letter."""
        return self._outcome if pd.notna(self._resolved) and self._resolved < today else "live"

    def life_if_done(self, today):
        return (self._resolved - self.announced).days if self.status(today) in ("C", "S") else None


def load():
    return sorted((Deal(r) for r in DEALS_RAW.splitlines()), key=lambda d: (d.announced, d.ticker))


class HazardPrior:
    """Weekly completion and break hazards: observed deal-weeks blended with the notebook's prior (6% break share, 20 weeks)."""

    def __init__(self):
        self.weeks, self.done, self.broken = 0, 0, 0
        self.pc, self.pb = (1 - 0.06) / 20, 0.06 / 20

    def p_complete(self):
        hc = (self.done + self.pc * 100) / (self.weeks + 100)
        hb = (self.broken + self.pb * 1000) / (self.weeks + 1000)
        return hc / (hc + hb), 7 / (hc + hb)                           # probability of closing, expected days to an end
