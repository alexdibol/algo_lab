"""Gaussian HMM on trend, volatility and efficiency. States: 0 calm, 1 normal, 2 turbulent. Forward filter only."""
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from hmmlearn.hmm import GaussianHMM

COLS = ["ret_21", "vol_yz_20", "eff_ratio"]


class FilteredRegimeModel:
    def __init__(self, n=3, seed=42, restarts=3):
        self.n, self.seed, self.restarts = n, seed, restarts

    @staticmethod
    def frame(f):
        x = f[COLS].copy()
        x["vol_yz_20"] = np.log(x["vol_yz_20"])
        return x.replace([np.inf, -np.inf], np.nan).dropna()

    def fit(self, x):
        self.mu, self.sd = x.mean(), x.std().replace(0, 1.0)
        z, best = ((x - self.mu) / self.sd).values, None
        for r in range(self.restarts):
            m = GaussianHMM(self.n, covariance_type="full", n_iter=300, tol=1e-4, random_state=self.seed + r)
            try:
                m.fit(z)
                s = m.score(z)
            except Exception:
                continue
            if np.isfinite(s) and (best is None or s > best[0]):
                best = (s, m)
        if best is None:
            raise RuntimeError("the regime model did not converge")
        m = best[1]
        o = np.argsort(m.means_[:, COLS.index("vol_yz_20")])
        self.means, self.covs = m.means_[o], m.covars_[o] + 1e-6 * np.eye(z.shape[1])
        self.start = np.clip(m.startprob_[o], 1e-6, None); self.start /= self.start.sum()
        self.trans = m.transmat_[np.ix_(o, o)] + 1e-9
        self.trans /= self.trans.sum(1, keepdims=True)
        return self

    def filter(self, x):
        z = ((x - self.mu) / self.sd).values
        ll = np.column_stack([multivariate_normal(self.means[k], self.covs[k], allow_singular=True).logpdf(z) for k in range(self.n)])
        lik = np.exp(ll - ll.max(axis=1, keepdims=True))
        a, out = self.start, np.empty_like(lik)
        for t in range(len(z)):
            p = (a if t == 0 else a @ self.trans) * lik[t]
            a = p / p.sum() if p.sum() > 0 else a
            out[t] = a
        return pd.DataFrame(out, x.index, [f"regime_p{k}" for k in range(self.n)])
