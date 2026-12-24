"""Asset, cross-sectional and macro features. Nothing here looks past the last row it is given."""
import numpy as np
import pandas as pd
from config import *

SQ252 = np.sqrt(252)
XS = ["mom_21", "mom_63", "mom_126", "mom_12_1", "rad_mom_252", "dist_sma200", "vol_63", "rsi_14"]


def synthetic_term(vix):
    """Stand-in for VIX / VIX3M - 1.

    VIX3M is not in the core index feed. A mean-reverting variance process implies that three-month
    volatility sits between today's VIX and its one-year median, so that value is used instead.
    Positive values still mean 'short-dated volatility above longer-dated volatility' (stress).
    """
    long_run = vix.rolling(252, min_periods=60).median() * 1.10
    three_month = np.sqrt(0.60 * vix ** 2 + 0.40 * long_run ** 2)
    return vix / three_month - 1


def rsi(p, n=14):
    d = p.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def asset_features(o, h, l, c):
    lr = np.log(c).diff()
    spy = lr["SPY"]
    f = {}
    for n in (5, 21, 63, 126, 252):
        f[f"mom_{n}"] = np.log(c / c.shift(n))
    f["mom_12_1"] = np.log(c.shift(21) / c.shift(252))
    f["rev_1"] = lr
    for n in (21, 63, 252):
        f[f"vol_{n}"] = lr.rolling(n).std() * SQ252
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    f["gk_vol_21"] = np.sqrt(gk.clip(lower=0).rolling(21).mean() * 252)
    f["vol_ratio"] = f["vol_21"] / f["vol_63"]
    f["rad_mom_252"] = f["mom_252"] / f["vol_252"]
    f["rad_mom_63"] = f["mom_63"] / (f["vol_63"] * 0.5)
    f["dist_sma50"] = c / c.rolling(50).mean() - 1
    f["dist_sma200"] = c / c.rolling(200).mean() - 1
    f["rsi_14"] = c.apply(rsi)
    f["dd_252"] = c / c.rolling(252).max() - 1
    f["skew_63"], f["kurt_63"] = lr.rolling(63).skew(), lr.rolling(63).kurt()
    f["beta_63"] = lr.apply(lambda x: x.rolling(63).cov(spy)).div(spy.rolling(63).var(), axis=0)
    f["corr_spy_63"] = lr.apply(lambda x: x.rolling(63).corr(spy))
    f = {k: v[RISKY] for k, v in f.items()}
    for k in XS:
        f[k + "_xr"] = f[k].rank(axis=1, pct=True)
    vol_d = lr[RISKY].rolling(63).std()
    fwd = np.log(c.shift(-HORIZON) / c)[RISKY]
    return f, fwd, fwd / (vol_d * np.sqrt(HORIZON))


def macro_features(c, vix, rate):
    """rate: annual short rate from LEAN's built-in risk-free model.
    Yield moves are inferred from IEF (duration about 7.5) because the core feed has no yield index."""
    lr = np.log(c).diff()
    ief, spy = lr["IEF"], lr["SPY"]
    dy10 = -(ief - rate.shift(1) / 252) / 7.5 * 100           # daily change of the 10-year area, in % points
    m = pd.DataFrame(index=c.index)
    m["vix_z"] = (vix - vix.rolling(252).mean()) / vix.rolling(252).std()
    m["vix_term"] = synthetic_term(vix)
    m["vix_chg_5"] = np.log(vix / vix.shift(5))
    m["tnx_chg_21"] = dy10.rolling(21).sum()
    curve = dy10.cumsum() - 100 * rate                        # slope up to a constant
    m["curve"] = curve - curve.rolling(756, min_periods=252).mean()
    m["curve_chg_63"] = curve.diff(63)
    rel = lambda a, n: np.log(c[a] / c[a].shift(n)) - np.log(c["IEF"] / c["IEF"].shift(n))
    m["credit_21"], m["credit_63"], m["ig_spread_63"] = rel("HYG", 21), rel("HYG", 63), rel("LQD", 63)
    m["stock_bond_corr_63"] = spy.rolling(63).corr(ief)
    m["eq_avg_corr_63"] = pd.concat([spy.rolling(63).corr(lr[t]) for t in ("IWM", "EFA", "EEM")], axis=1).mean(axis=1)
    m["breadth_200"] = (c[RISKY] > c[RISKY].rolling(200).mean()).mean(axis=1)
    m["spy_vol_21"] = spy.rolling(21).std() * SQ252
    m["spy_mom_21"] = np.log(c["SPY"] / c["SPY"].shift(21))
    return m.replace([np.inf, -np.inf], np.nan)


def long_panel(f, macro, rows=None):
    """Stack to one row per (date, asset); assets get one-hot columns instead of a category."""
    idx = macro.index if rows is None else macro.index[-rows:]
    blocks = []
    for t in RISKY:
        x = pd.DataFrame({k: v[t].reindex(idx) for k, v in f.items()})
        for u in RISKY:
            x["is_" + u] = float(u == t)
        blocks.append(x.join(macro.loc[idx]).assign(ticker=t))
    p = pd.concat(blocks)
    p.index.name = "date"
    return p.set_index("ticker", append=True).replace([np.inf, -np.inf], np.nan).sort_index()
