"""Rolling table of closes and dollar volumes, abnormal returns, and the detector of news-like events."""
import numpy as np
import pandas as pd

KEEP = 130
MIN_PRICE, MIN_ADV, MIN_MOVE = 5.0, 3e6, 0.03


class EventPanel:
    def __init__(self):
        self.close, self.dollar = pd.DataFrame(), pd.DataFrame()

    def merge(self, close, dollar):
        """Add the look-back of names that have just joined the universe."""
        new = [c for c in close.columns if c not in self.close.columns]
        if new:
            self.close = pd.concat([self.close, close[new]], axis=1).sort_index().iloc[-KEEP:]
            self.dollar = pd.concat([self.dollar, dollar[new]], axis=1).sort_index().iloc[-KEEP:]

    def append(self, day, close, dollar):
        if len(self.close) and day <= self.close.index[-1]:
            return False
        self.close = pd.concat([self.close, pd.DataFrame([close], index=[day])]).iloc[-KEEP:]
        self.dollar = pd.concat([self.dollar, pd.DataFrame([dollar], index=[day])]).iloc[-KEEP:]
        if len(self.close) % 25 == 0:                                   # forget names that stopped trading
            live = self.close.columns[self.close.iloc[-30:].notna().any()]
            self.close, self.dollar = self.close[live], self.dollar[live]
        return True

    def compute(self):
        c = self.close
        r = c.pct_change(fill_method=None)
        r = r.mask((r > 3) | (r < -0.95))
        self.adv = self.dollar.rolling(20, min_periods=10).median().shift(1)
        liquid = (c.shift(1) > MIN_PRICE) & (self.adv > MIN_ADV)
        self.market = r.where(liquid).clip(-.5, .5).mean(axis=1).fillna(0)          # equal-weighted liquid stocks
        self.abn = r.sub(self.market, axis=0)
        self.vol = self.abn.clip(-.3, .3).rolling(60, min_periods=20).std().shift(1)
        self.cum = self.abn.fillna(0).cumsum()
        self.liquid = liquid

    def events(self, min_shock):
        """Events of the day BEFORE the last one: the reaction of the following session is then known too."""
        if len(self.close) < 70:
            return pd.DataFrame()
        i = -2
        day, last = self.close.index[i], self.close.index[-1]
        move, vol, adv = self.abn.iloc[i], self.vol.iloc[i], self.adv.iloc[i]
        shock = (move / vol).clip(-15, 15)
        ok = self.liquid.iloc[i] & (move.abs() > MIN_MOVE) & (shock.abs() >= min_shock) & self.close.iloc[-1].notna()
        names = ok.index[ok.fillna(False).astype(bool)]
        if len(names) == 0:
            return pd.DataFrame()
        cum = self.cum
        e = pd.DataFrame({"move": move[names], "shock": shock[names], "vol": vol[names],
                          "mom20": (cum.iloc[i - 1] - cum.iloc[i - 21])[names], "mom5": (cum.iloc[i - 1] - cum.iloc[i - 6])[names],
                          "next1": self.abn.iloc[-1][names].fillna(0),
                          "avol": np.log((self.dollar.iloc[i] / adv)[names].clip(.05, 200)), "ladv": np.log(adv[names])})
        e["day"], e["entry"] = day, last
        return e.dropna()

    def drift(self, name, entry, horizon):
        """Abnormal return from the entry close to 'horizon' sessions later; None while it is still running."""
        if entry not in self.cum.index:
            return np.nan
        i = self.cum.index.get_loc(entry)
        if i + horizon >= len(self.cum):
            return None
        return float(self.cum[name].iloc[i + horizon] - self.cum[name].iloc[i]) if name in self.cum.columns else np.nan
