"""From twelve return streams to capital: covariance, equal risk contribution and the risk gate."""
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

VOL_TARGET, MAX_GROSS, MAX_RISK_SHARE, MAX_BETA = 0.05, 4.0, 0.25, 0.20
DD_SOFT, DD_HARD, DD_FLOOR = 0.04, 0.10, 0.50
VOL_FLOOR, COV_DAYS, MIN_HIST, HALFLIFE = 0.02, 504, 252, 42


def estimates(R, spx):
    """What may be known today. A strategy needs a year of history and a live return."""
    el = [k for k in R if R[k].notna().sum() >= MIN_HIST and np.isfinite(R[k].iloc[-1]) and R[k].iloc[-MIN_HIST:].std() > 0]
    if len(el) < 3:
        return None
    X = R[el].tail(COV_DAYS).dropna()
    v = X.std().values
    cov = LedoitWolf().fit(X.values / v).covariance_ * np.outer(v, v) * 252       # shrink correlations, not raw covariances
    w = 0.5 ** (np.arange(len(X))[::-1] / HALFLIFE)
    fast = (X.values * (w / w.sum())[:, None]).T @ X.values * 252
    for c in (cov, fast):                                                           # quiet months are not low risk
        f = np.maximum(1, VOL_FLOOR / np.sqrt(np.diag(c)))
        c *= np.outer(f, f)
    m = spx.reindex(X.index).fillna(0)
    return dict(el=el, cov=cov, fast=fast, sd=np.sqrt(np.diag(cov)), beta=X.apply(lambda c: c.cov(m) / m.var()).values,
                ret12=(R[el].tail(252).sum() / (R[el].tail(252).std() * 252 ** .5)).values)


def risk_parity(C):
    """Equal risk contribution (Spinu's convex problem, cyclical coordinate descent)."""
    s = np.sqrt(np.diag(C))
    Q, n = C / np.outer(s, s), len(C)
    b, x = np.full(n, 1 / n), np.full(n, n ** -.5)
    for _ in range(300):
        old = x.copy()
        for i in range(n):
            c = Q[i] @ x - Q[i, i] * x[i]
            x[i] = (-c + np.sqrt(c * c + 4 * b[i])) / 2
        if np.abs(x - old).max() < 1e-9:
            break
    return x / s


def risk_gate(w, E, drawdown):
    """Every proposal passes through these limits: risk share, volatility, gross exposure, beta, drawdown."""
    w = np.clip(np.nan_to_num(w), 0, None)
    if w.sum() <= 0:
        return np.zeros(len(w)), ["empty"]
    hit, rs = [], w * E["sd"]
    rs = rs / rs.sum()
    cap = max(MAX_RISK_SHARE, 1.05 / (rs > 0).sum())
    free = np.ones(len(rs), bool)
    while (free & (rs > cap + 1e-9)).any():
        hit = ["risk share"]
        over = free & (rs > cap + 1e-9)
        rs[over], free = cap, free & ~over
        if rs[free].sum() <= 0:
            break
        rs[free] *= (1 - cap * (~free).sum()) / rs[free].sum()
    w = rs / E["sd"]
    risk = max(np.sqrt(w @ E["cov"] @ w), np.sqrt(max(w @ E["fast"] @ w, 1e-12)))     # the more cautious of two forecasts
    w = w * VOL_TARGET / risk
    if w.sum() > MAX_GROSS:
        w *= MAX_GROSS / w.sum(); hit.append("gross")
    if abs(w @ E["beta"]) > MAX_BETA:
        w *= MAX_BETA / abs(w @ E["beta"]); hit.append("beta")
    if drawdown > DD_SOFT:
        w *= 1 - (1 - DD_FLOOR) * min((drawdown - DD_SOFT) / (DD_HARD - DD_SOFT), 1); hit.append("drawdown")
    return w, hit


def allocate(E, rule):
    if rule == "equal":
        return np.ones(len(E["el"]))
    w = risk_parity(E["cov"])
    if rule == "trend_tilt":                                                          # hold less of what has been losing
        s = E["ret12"]
        z = (s - s.mean()) / s.std() if s.std() > 0 else s * 0
        w = w * np.clip(1 + .5 * z, 0, 2)
    return w
