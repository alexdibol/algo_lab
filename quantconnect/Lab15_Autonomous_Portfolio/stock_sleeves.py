"""Three strategies on the 100 largest S&P 500 members: pairs, news drift and equity factors.

They run as virtual books from the first day. Their own returns decide later how much capital they receive.
"""
import numpy as np
import pandas as pd

NAMES = ["Pairs trading", "News drift", "Equity factors"]


class StockSleeves:
    def __init__(self, n_pairs=10, n_side=15):
        self.n_pairs, self.n_side = n_pairs, n_side
        self.pairs, self.pair_age, self.events, self.factor = [], 10 ** 6, [], {}
        self.past = []                                                   # weights of the last two days
        self.returns = {k: {} for k in NAMES}

    # ------------------------------------------------------------ Lab 4: distance pairs, one year to form, six months to trade
    def _form_pairs(self, px, members):
        f = px[members].iloc[-253:].dropna(axis=1)
        self.pairs, self.pair_age = [], 0
        if f.shape[1] < 20 or len(f) < 253:
            return
        x = (f / f.iloc[0]).values
        q = (x ** 2).sum(0)
        d = q[:, None] + q[None] - 2 * x.T @ x
        d[np.tril_indices(len(q))] = np.inf
        used = set()
        for k in np.argsort(d, axis=None)[:3000]:
            i, j = np.unravel_index(k, d.shape)
            if i in used or j in used:
                continue
            used |= {i, j}
            self.pairs.append(dict(a=f.columns[i], b=f.columns[j], sd=(x[:, i] - x[:, j]).std(), a0=f.iloc[0, i], b0=f.iloc[0, j], pos=0))
            if len(self.pairs) == self.n_pairs:
                break

    def _pairs(self, px, members):
        self.pair_age += 1
        if self.pair_age >= 126:
            self._form_pairs(px, members)
        w, last = {}, px.iloc[-1]
        for p in self.pairs:
            z = (last.get(p["a"], np.nan) / p["a0"] - last.get(p["b"], np.nan) / p["b0"]) / p["sd"]
            if not np.isfinite(z):
                p["pos"] = 0
            elif p["pos"] == 0 and abs(z) > 2:
                p["pos"] = -int(np.sign(z))
            elif p["pos"] != 0 and z * p["pos"] >= 0:
                p["pos"] = 0
            if p["pos"]:
                w[p["a"]] = w.get(p["a"], 0) + p["pos"] / self.n_pairs
                w[p["b"]] = w.get(p["b"], 0) - p["pos"] / self.n_pairs
        return w

    # ------------------------------------------------------------ Lab 7: follow shocks above 5% and four standard deviations
    def _news(self, r, members):
        ab = r[members].sub(r[members].mean(axis=1), axis=0)
        z = ab.iloc[-1] / ab.iloc[-61:-1].std()
        hit = z.index[(z.abs() > 4) & (ab.iloc[-1].abs() > .05)]
        self.events = [(n, s, a + 1) for n, s, a in self.events if a + 1 < 20] + [(n, float(np.sign(ab[n].iloc[-1])), 0) for n in hit]
        w = {}
        for n, s, _ in self.events:
            w[n] = float(np.clip(w.get(n, 0) + s, -1, 1))
        k = max(sum(abs(x) for x in w.values()), 10)
        w = {n: x / k for n, x in w.items()}
        if w:
            w["SPY"] = -sum(w.values())                                  # market hedge
        return w

    # ------------------------------------------------------------ Lab 12: momentum, low risk and reversal; beta-scaled legs
    def _factors(self, px, r, members):
        u = [n for n in members if px[n].iloc[-253:].notna().all()]
        if len(u) < 2 * self.n_side:
            return {}
        rank = lambda s: s.rank(pct=True) - .5
        c, y, mkt = px[u], r[u].iloc[-252:], r[members].iloc[-252:].mean(axis=1)
        score = rank(c.iloc[-22] / c.iloc[-253]) - rank(y.std()) - rank(c.iloc[-1] / c.iloc[-22])
        beta = y.apply(lambda s: s.cov(mkt)) / mkt.var()
        o = score.sort_values().index
        lo, hi = o[:self.n_side], o[-self.n_side:]
        w = pd.concat([pd.Series(1 / self.n_side / max(beta[hi].mean(), .4), hi), pd.Series(-1 / self.n_side / max(beta[lo].mean(), .4), lo)])
        return (w / w.abs().sum() * 2).to_dict()

    # ------------------------------------------------------------ one call per finished day
    def step(self, px, members, new_month, cash):
        """px: closes of the members plus SPY and every name still held. Returns today's weights of the three sleeves."""
        r = px.iloc[-262:].pct_change(fill_method=None).clip(-.95, 3)
        today = r.iloc[-1]
        if len(self.past) == 2:                                          # weights of two closes ago earn today's return
            for k in NAMES:
                old, before = self.past[0][k], self.past[1][k]
                pnl = sum(w * (0.0 if not np.isfinite(today.get(n, np.nan)) else today[n] - cash) for n, w in old.items())
                turn = sum(abs(before.get(n, 0) - old.get(n, 0)) for n in set(old) | set(before))
                short = -sum(min(w, 0) for w in old.values())
                self.returns[k][px.index[-1]] = pnl - turn * 10 / 1e4 - short * .005 / 252
        if new_month or not self.factor:
            self.factor = self._factors(px, r, members)
        w = {"Pairs trading": self._pairs(px, members), "News drift": self._news(r, members), "Equity factors": dict(self.factor)}
        self.past = (self.past + [w])[-2:]
        return w

    def held(self):
        return {n for d in self.past for w in d.values() for n in w} | {n for p in self.pairs for n in (p["a"], p["b"])}
