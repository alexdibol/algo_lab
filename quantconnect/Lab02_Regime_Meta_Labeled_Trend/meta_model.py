"""Triple-barrier labels, sample uniqueness and the stacked secondary model that sizes the bet."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import trend_vote
from regime import FilteredRegimeModel

SEED, MAX_HOLD, VOL_SPAN = 42, 10, 50


def triple_barrier(data, side):
    """Did the trend vote's trade hit +1 horizon-volatility before -1 (or finish positive after 10 days)?"""
    c, h, l = (data[k].values for k in ("close", "high", "low"))
    hv = (np.log(data["close"]).diff().ewm(span=VOL_SPAN).std() * np.sqrt(MAX_HOLD)).values
    pos, rows = data.index.get_indexer(side.index), []
    for p, s in zip(pos, side.values):
        end = p + MAX_HOLD
        if s == 0 or hv[p] != hv[p] or end >= len(c):
            continue
        up, dn, res = c[p] * (1 + hv[p]), c[p] * (1 - hv[p]), None
        for j in range(p + 1, end + 1):
            a, b = h[j] >= up, l[j] <= dn
            if a and b: res = (j, 0); break                     # both in one bar: assume the stop came first
            if a: res = (j, int(s > 0)); break
            if b: res = (j, int(s < 0)); break
        rows.append((data.index[p], p, *(res or (end, int((c[end] / c[p] - 1) * s > 0)))))
    ev = pd.DataFrame(rows, columns=["date", "start", "stop", "label"]).set_index("date")
    # overlapping trades share information: weight each by its average uniqueness
    load = np.zeros(len(c) + 2)
    np.add.at(load, ev["start"].values + 1, 1); np.add.at(load, ev["stop"].values + 1, -1)
    inv = 1.0 / np.maximum(np.cumsum(load), 1)
    cum = np.r_[0, np.cumsum(inv)]
    u = (cum[ev["stop"].values + 1] - cum[ev["start"].values + 1]) / (ev["stop"] - ev["start"]).values
    ev["weight"] = u / u.mean()
    return ev


def _models():
    return {"gbm": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=60, subsample=0.7, subsample_freq=1,
                                      colsample_bytree=0.6, reg_lambda=2.0, random_state=SEED, verbose=-1, n_jobs=1),
            "trees": ExtraTreesClassifier(300, max_depth=6, min_samples_leaf=60, max_features=0.3, n_jobs=-1, random_state=SEED),
            "logit": make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))}


def _fit(name, m, x, y, w):
    return m.fit(x, y, logisticregression__sample_weight=w) if name == "logit" else m.fit(x, y, sample_weight=w)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def design(f, regime):
    vote = trend_vote(f)
    x = f.join(regime)
    return x.assign(side=np.sign(vote), vote_strength=vote.abs() / 7)


class MetaModel:
    """Fitted only on trades that were finished before the refit date."""
    ready = False

    def fit(self, data, f):
        f = f.dropna()
        side = np.sign(trend_vote(f))
        ev = triple_barrier(data, side)
        obs = FilteredRegimeModel.frame(f)
        self.regime = FilteredRegimeModel().fit(obs)
        x = design(f, self.regime.filter(obs)).loc[ev.index].dropna()
        ev = ev.loc[x.index]
        y, w = ev["label"].values, ev["weight"].values
        cut = int(len(x) * 0.8)
        inner = np.flatnonzero(ev["stop"].values[:cut] < ev["start"].values[cut])      # purge trades that overlap the slice
        val = {k: _fit(k, m, x.iloc[inner], y[inner], w[inner]).predict_proba(x.iloc[cut:])[:, 1] for k, m in _models().items()}
        z = np.column_stack([_logit(v) for v in val.values()])
        self.stack = LogisticRegression(C=1.0).fit(z, y[cut:], sample_weight=w[cut:]) if len(set(y[cut:])) == 2 else None
        self.models = {k: _fit(k, m, x, y, w) for k, m in _models().items()}
        self.models["trees"].n_jobs = 1                                 # one row at a time is faster without a thread pool
        self.cols, self.ready, self.n = list(x.columns), True, len(x)
        return self

    def score(self, f):
        """Side, probability of success and regime probabilities for the last row of f."""
        obs = FilteredRegimeModel.frame(f)
        reg = self.regime.filter(obs)
        x = design(f, reg)[self.cols].iloc[[-1]]
        if x.isna().any(axis=1).iloc[0]:
            return None
        z = np.column_stack([_logit(m.predict_proba(x)[:, 1]) for m in self.models.values()])
        p = self.stack.predict_proba(z)[0, 1] if self.stack is not None else 1 / (1 + np.exp(-z.mean()))
        return float(x["side"].iloc[0]), float(p), reg.iloc[-1].values


def bet_size(p):
    """Map a probability of success to a size between 0 and 1 (Lopez de Prado, 2018, ch. 10)."""
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return max(0.0, 2 * norm.cdf((p - 0.5) / np.sqrt(p * (1 - p))) - 1)
