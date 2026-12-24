"""Pair statistics on a one-year formation window: Engle-Granger, half-life, distance and correlation."""
import itertools
import numpy as np
import pandas as pd
from statsmodels.tsa.adfvalues import mackinnonp


def eg_test(Y, X):
    """Engle-Granger on many pairs at once. Y, X: (days, pairs) log prices. ADF with one lag on the residuals."""
    ym, xm = Y.mean(0), X.mean(0)
    beta = ((X - xm) * (Y - ym)).sum(0) / ((X - xm) ** 2).sum(0)
    alpha = ym - beta * xm
    e = Y - alpha - beta * X
    de = np.diff(e, axis=0)
    y, x1, x2 = de[1:], e[1:-1], de[:-1]
    s11, s22, s12 = (x1 * x1).sum(0), (x2 * x2).sum(0), (x1 * x2).sum(0)
    s1y, s2y = (x1 * y).sum(0), (x2 * y).sum(0)
    det = s11 * s22 - s12 ** 2
    g, d = (s22 * s1y - s12 * s2y) / det, (s11 * s2y - s12 * s1y) / det
    sig2 = ((y - g * x1 - d * x2) ** 2).sum(0) / (y.shape[0] - 2)
    t = g / np.sqrt(sig2 * s22 / det)
    return beta, alpha, e, t


def half_life(e):
    lag, de = e[:-1], np.diff(e, axis=0)
    lc = lag - lag.mean(0)
    phi = (lc * (de - de.mean(0))).sum(0) / (lc ** 2).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((phi < 0) & (phi > -1), -np.log(2) / np.log1p(phi), np.inf)


def candidate_pairs(prices, sectors):
    """Every within-sector pair of the formation window with all its statistics."""
    px = prices.dropna(axis=1)
    names = [n for n in px.columns if n in sectors]
    px = px[names]
    ia, ib = [], []
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(sectors[n], []).append(i)
    for ix in groups.values():
        for a, b in itertools.combinations(ix, 2):
            ia.append(a); ib.append(b)
    if not ia:
        return pd.DataFrame()
    ia, ib = np.array(ia), np.array(ib)
    lp, nrm = np.log(px.values), px.values / px.values[0]
    beta, alpha, e, t = eg_test(lp[:, ia], lp[:, ib])
    r = np.diff(lp, axis=0)
    z = (r - r.mean(0)) / r.std(0)
    spread = nrm[:, ia] - nrm[:, ib]
    c = pd.DataFrame({"a": [names[i] for i in ia], "b": [names[i] for i in ib], "beta": beta, "alpha": alpha, "adf_t": t,
                      "hl": half_life(e), "mu": e.mean(0), "sd": e.std(0), "corr": (z[:, ia] * z[:, ib]).mean(0),
                      "ssd": (spread ** 2).sum(0), "d_mu": spread.mean(0), "d_sd": spread.std(0),
                      "a0": px.values[0][ia], "b0": px.values[0][ib]})
    return c.replace([np.inf, -np.inf], np.nan).dropna(subset=["beta", "adf_t", "sd"])


def select(cands, method, n_pairs):
    """COINT: p < 5% and a half-life of 1 to 63 days (the notebook's practitioner baseline). DISTANCE: Gatev et al."""
    if cands.empty:
        return cands
    if method == "distance":
        return cands.nsmallest(n_pairs, "ssd")
    if method == "correlation":
        return cands.nlargest(n_pairs, "corr")
    short = cands[cands["adf_t"] < -2.5].copy()                       # the slow p-value is only needed for plausible pairs
    short["p"] = [mackinnonp(t, regression="c", N=2) for t in short["adf_t"]]
    short = short[(short["p"] < 0.05) & short["hl"].between(1, 63)]
    return short.nsmallest(n_pairs, "p")
