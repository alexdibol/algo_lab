"""Three-state Gaussian HMM. Probabilities come from the forward filter only, so no hindsight leaks in."""
import numpy as np
from scipy.stats import multivariate_normal
from hmmlearn.hmm import GaussianHMM
from config import HMM_STATES


class RegimeModel:
    def __init__(self):
        self.model = None

    @staticmethod
    def observations(spy_ret, macro):
        """SPY return, log realised volatility, volatility term structure, one-month credit momentum."""
        x = macro[["vix_term", "credit_21"]].fillna(0.0)
        x.insert(0, "log_rvol", np.log(macro["spy_vol_21"].clip(lower=0.01)))
        x.insert(0, "spy_ret", spy_ret)
        return x.dropna()

    def fit(self, obs):
        self.mu, self.sd = obs.mean().values, obs.std().replace(0, 1).values
        z = (obs.values - self.mu) / self.sd
        best, score = None, -np.inf
        for seed in (0, 1, 2):
            m = GaussianHMM(HMM_STATES, covariance_type="full", n_iter=200, tol=1e-4, random_state=seed, min_covar=1e-3)
            try:
                m.fit(z)
                s = m.score(z)
            except Exception:
                continue
            if np.isfinite(s) and s > score:
                best, score = m, s
        if best is not None:
            self.model, self.order = best, np.argsort(best.means_[:, 1])     # calm -> stress by volatility

    def filter(self, obs):
        """P(state today | data up to today) for the last row: calm, mid, stress."""
        if self.model is None or len(obs) == 0:
            return np.full(HMM_STATES, 1 / HMM_STATES)
        z = (obs.values - self.mu) / self.sd
        m = self.model
        logp = np.column_stack([multivariate_normal(m.means_[k], m.covars_[k], allow_singular=True).logpdf(z)
                                for k in range(HMM_STATES)])
        a = np.full(HMM_STATES, 1 / HMM_STATES)
        for row in logp:
            a = (a @ m.transmat_) * np.exp(row - row.max())
            a = a / a.sum() if a.sum() > 0 else np.full(HMM_STATES, 1 / HMM_STATES)
        return a[self.order]
