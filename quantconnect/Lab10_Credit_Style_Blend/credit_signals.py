"""Five credit styles on a rate-hedged high-yield position. Every line uses past data only.

"Selling protection" on CDX HY is rebuilt as: long HYG, short 0.80 IEI. That leaves the return paid for credit risk.
"""
import numpy as np
import pandas as pd

VOL_TARGET, MAX_LEV, BAND = 0.05, 2.0, 0.20
HEDGE = {"HYG": ("IEI", 0.80), "LQD": ("IEF", 1.10)}                 # duration match used in the notebook
DELAY = 1                                                            # signal at one close, traded at the next open


def vol(r, hl=42):
    return r.ewm(halflife=hl, min_periods=60).std() * 252 ** .5


def zscore(s, win):
    m = win // 3
    return (s - s.rolling(win, min_periods=m).mean()) / s.rolling(win, min_periods=m).std()


def trend(r, n):
    return r.rolling(n).sum() / (r.rolling(n).std() * n ** .5)


def distribution_yield(total, price, n=252):
    """Trailing one-year distributions / price, from the gap between total-return and price-only series."""
    return (total / total.shift(n)) / (price / price.shift(n)) - 1


def build(sig, r, v=None):
    """Signal in [-1, 1] times the notional that carries 5% risk; trades only after a 20% drift."""
    unit = (VOL_TARGET / (vol(r) if v is None else v)).clip(upper=MAX_LEV).fillna(0).values
    want, cur, out = (sig.clip(-1, 1).fillna(0).values * unit), 0.0, np.zeros(len(r))
    for i, (x, full) in enumerate(zip(want, unit)):
        if abs(x - cur) > BAND * full or (x == 0 and cur != 0):
            cur = x
        out[i] = cur
    return pd.Series(out, r.index)


def term_ratio(vix):
    """Stand-in for VIX / VIX3M: three-month volatility is placed between today's VIX and its one-year median."""
    long_run = vix.rolling(252, min_periods=60).median() * 1.10
    return vix / np.sqrt(0.60 * vix ** 2 + 0.40 * long_run ** 2)


def positions(total, price, vix, cash):
    """total / price: dividend-adjusted and unadjusted closes. cash: daily short rate.
    Returns the table of style positions (notional / capital), the beta used by Compression and style returns."""
    R = total.pct_change()
    ex = {t: R[t] - k * R[h] - (1 - k) * cash for t, (h, k) in HEDGE.items()}
    hy, ig, eq = ex["HYG"].fillna(0), ex["LQD"].fillna(0), (R["SPY"] - cash).fillna(0)

    # Spread proxies built from fund distributions (the notebook reads Moody's Baa spread from FRED)
    hy_spread = distribution_yield(total["HYG"], price["HYG"]) - distribution_yield(total["IEI"], price["IEI"])
    ig_spread = distribution_yield(total["LQD"], price["LQD"]) - distribution_yield(total["IEF"], price["IEF"])
    weekly = ig_spread[ig_spread.index.dayofweek == 4]
    value = ((weekly - weekly.rolling(520, min_periods=260).mean()) / weekly.rolling(520, min_periods=260).std())
    value = value.reindex(total.index, method="ffill")

    beta = hy.rolling(252, min_periods=126).cov(ig) / ig.rolling(252, min_periods=126).var()
    b = beta.shift(1).fillna(1.5).clip(.5, 3)
    rv = hy - b * ig                                                  # high yield against investment grade
    sig = {
        "Carry": zscore(hy_spread / vol(hy).shift(1), 756),           # paid well per unit of risk, against three years
        "Value": value,                                               # spread wide against its own ten years
        "Momentum": (trend(hy, 63) + trend(hy, 126) + trend(hy, 252)) / 3,
        "Equity lead": trend(eq, 21),                                 # last month's equity move spills into credit
        "Compression": trend(rv, 126)}
    ret = {k: (rv if k == "Compression" else hy) for k in sig}
    pos = pd.DataFrame({k: build(sig[k], ret[k]) for k in sig})
    calm = (term_ratio(vix).rolling(5).mean() < 1.0).astype(float)
    pos["Premium"] = build(pd.Series(1.0, hy.index), hy)              # always sell protection
    pos["Premium + stress exit"] = build(calm, hy)                    # ... except when short-dated volatility spikes
    ret["Premium"] = ret["Premium + stress exit"] = hy
    return pos, b, pd.DataFrame(ret)


STYLES = ["Carry", "Value", "Momentum", "Equity lead", "Compression"]


def blend_weights(pos, b, ret, mode):
    """Turn the last row of style positions into ETF weights. mode: blend, or the name of one style."""
    cols = STYLES if mode == "blend" else [mode]
    pnl = (pos[cols].shift(DELAY + 1) * ret[cols]).mean(axis=1)       # the blend's own past, for its risk target
    v = float(vol(pnl[pnl.ne(0).cumsum() > 0]).iloc[-1]) if (pnl != 0).sum() > 80 else np.nan
    scale = min(VOL_TARGET / v, 3.0) if np.isfinite(v) and v > 0 and mode == "blend" else 1.0
    last = pos[cols].iloc[-1] / len(cols) * scale
    hy_n = float(last.sum())                                          # every style is long or short the HY package
    ig_n = -float(last.get("Compression", 0.0)) * float(b.iloc[-1])   # Compression also shorts the IG package
    w = {"HYG": hy_n, "IEI": -HEDGE["HYG"][1] * hy_n, "LQD": ig_n, "IEF": -HEDGE["LQD"][1] * ig_n}
    gross = sum(abs(x) for x in w.values())
    return {k: x * min(1.0, 1.9 / gross) if gross > 0 else 0.0 for k, x in w.items()}, last
