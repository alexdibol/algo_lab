"""Covariance, Black-Litterman fusion and the daily convex allocation problem."""
import numpy as np
import cvxpy as cp
from sklearn.covariance import LedoitWolf
from config import *

N = len(TICKERS)
REF = np.array([W_REF[t] for t in TICKERS])
EQ = np.array([UNIVERSE[t] in ("us_equity", "intl_equity") for t in TICKERS], float)


def covariance(rets):
    """Half Ledoit-Wolf over a year, half RiskMetrics EWMA, repaired to be positive definite. Daily units."""
    x = rets.tail(COV_LOOKBACK).fillna(0).values
    w = EWMA_LAMBDA ** np.arange(len(x))[::-1]
    ew = (x * (w / w.sum())[:, None]).T @ x
    s = COV_BLEND * LedoitWolf().fit(x).covariance_ + (1 - COV_BLEND) * ew
    val, vec = np.linalg.eigh((s + s.T) / 2)
    val = np.clip(val, 1e-10, None)
    return (vec * val) @ vec.T, np.sqrt(val)[:, None] * vec.T


def expected_returns(s, score, ic, desk):
    """Equilibrium prior + machine-learning views + committee views (all daily)."""
    pi, sd = BL_DELTA * s @ REF, np.sqrt(np.diag(s))
    P, Q, Om = [], [], []
    if score is not None:
        conf = float(np.clip(ic / 0.08, 0.05, 0.80))                              # trust is earned by realised skill
        for t in RISKY:
            i = TICKERS.index(t)
            row = np.zeros(N); row[i] = 1
            P.append(row); Q.append(pi[i] + max(ic, .01) * sd[i] * np.sqrt(HORIZON) * score[t] / HORIZON)
            Om.append(BL_TAU * s[i, i] * (1 - conf) / conf)
    conf = float(np.clip(0.6 * desk["confidence"], 0.05, 0.60))
    for c in CLASSES:
        tilt = desk["tilts"][c]
        if abs(tilt) < 0.05:
            continue
        ix = [i for i, t in enumerate(TICKERS) if UNIVERSE[t] == c]
        row = np.zeros(N); row[ix] = 1 / len(ix)
        var = row @ s @ row
        P.append(row); Q.append(row @ pi + AGENT_VIEW_IC * np.sqrt(var) * np.sqrt(HORIZON) / HORIZON * tilt)
        Om.append(BL_TAU * var * (1 - conf) / conf)
    if not P:
        return pi
    P, Q = np.array(P), np.array(Q)
    ts = BL_TAU * s
    return pi + ts @ P.T @ np.linalg.solve(P @ ts @ P.T + np.diag(Om), Q - P @ pi)


class Allocator:
    """max  mu'w - gamma/2 w'Sw - kappa|w - held|   s.t. fully invested, caps, equity cap, volatility budget."""

    def __init__(self):
        kappa = TC_BPS / 1e4 * TURNOVER_AVERSION / HORIZON * 252
        self.w = cp.Variable(N)
        self.mu, self.held = cp.Parameter(N), cp.Parameter(N)
        self.risk, self.vol = cp.Parameter((N, N)), cp.Parameter((N, N))
        self.cap, self.target = cp.Parameter(nonneg=True), cp.Parameter(nonneg=True)
        ub = np.array([1.0 if t == CASH else MAX_WEIGHT for t in TICKERS])
        goal = self.mu @ self.w - cp.sum_squares(self.risk @ self.w) - kappa * cp.norm1(self.w - self.held)
        rules = [cp.sum(self.w) == 1, self.w >= 0, self.w <= ub, EQ @ self.w <= self.cap, cp.norm(self.vol @ self.w, 2) <= self.target]
        self.problem = cp.Problem(cp.Maximize(goal), rules)

    def solve(self, mu, half, held, probs, desk, drawdown):
        gamma = BL_DELTA * (1 + REGIME_GAMMA_MULT * probs[-1])
        scale = float(np.dot(probs, REGIME_VOL_SCALE)) * desk["risk"]
        if drawdown < DD_SOFT:                                                    # drawdown brake
            scale *= 1 - min(1.0, (DD_SOFT - drawdown) / (DD_SOFT - DD_HARD)) * (1 - DD_FLOOR)
        self.mu.value, self.held.value = mu * 252, held
        self.risk.value, self.vol.value = np.sqrt(gamma / 2 * 252) * half, np.sqrt(252) * half
        self.cap.value = min(MAX_EQUITY, desk["cap"])
        self.target.value = max(TARGET_VOL * float(np.clip(scale, *RISK_SCALE_BOUNDS)), 0.01)
        for solver in ("CLARABEL", "ECOS", "SCS"):
            try:
                self.problem.solve(solver=solver)
            except Exception:
                continue
            if self.problem.status in ("optimal", "optimal_inaccurate") and self.w.value is not None:
                w = np.clip(self.w.value, 0, None)
                return w / w.sum()
        return held
