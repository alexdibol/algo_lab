"""CIRD - Curve-Informed Regime Detector.

Each market is in a hidden up / flat / down regime. Every day a Bayesian filter predicts (the regime may reset)
and updates (yesterday's return, in volatility units, is evidence). The slope of the futures curve is the prior
that applies after a reset: backwardation favours 'up', contango favours 'down'.
"""
import numpy as np

STATES = np.array([-1.0, 0.0, 1.0])
NU = 5                                       # Student-t tails
# (drift strength, regime length in days, curve weight): evidence weight.
# Frozen by the notebook on 1991-2009 data with maximum likelihood, never by profit. Eight leading detectors.
ENSEMBLE = {(0.075, 250, 0.0): .169, (0.100, 120, 0.5): .160, (0.075, 250, 0.5): .146, (0.100, 250, 0.0): .141,
            (0.075, 120, 0.5): .111, (0.100, 120, 0.0): .086, (0.100, 250, 0.5): .063, (0.075, 120, 1.0): .035}


class RegimeDetector:
    def __init__(self):
        self.p = {k: np.full(3, 1 / 3) for k in ENSEMBLE}
        self.var, self.n = None, 0
        self.total = sum(ENSEMBLE.values())

    @property
    def sigma(self):
        """Daily volatility: root mean square return, 60-day exponential span."""
        return max(np.sqrt(self.var), 1e-4) if self.var else np.nan

    @property
    def ready(self):
        return self.n >= 300

    def update(self, ret, slope):
        """ret: daily return of the contract actually held. slope: annualised log(front / next), > 0 = backwardation."""
        if not np.isfinite(ret):
            return
        if self.n >= 60:
            z = ret / self.sigma                                    # yesterday's volatility scales today's move
            carry = float(np.clip(slope / (self.sigma * np.sqrt(252)), -4, 4)) if np.isfinite(slope) else 0.0
            for (delta, days, kappa), p in self.p.items():
                prior = np.exp(carry * STATES * kappa)
                prior /= prior.sum()
                q = (1 - 1 / days) * p + prior / days               # predict
                loglik = -(NU + 1) / 2 * np.log1p((z - STATES * delta) ** 2 / (NU - 2))
                q = q * np.exp(loglik - loglik.max())               # update
                self.p[delta, days, kappa] = q / q.sum()
        a = 2 / 61
        self.var = ret ** 2 if self.var is None else (1 - a) * self.var + a * ret ** 2
        self.n += 1

    @property
    def signal(self):
        """P(up) - P(down), averaged over the ensemble. Between -1 and +1; it is also the position size."""
        return sum(w * (self.p[k][2] - self.p[k][0]) for k, w in ENSEMBLE.items()) / self.total
