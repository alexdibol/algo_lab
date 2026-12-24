"""Technical indicators written from scratch (same formulas as the notebook, slow loops vectorised)."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def sma(s, n): return s.rolling(n, min_periods=n).mean()
def ema(s, n): return s.ewm(span=n, adjust=False, min_periods=n).mean()
def wilder(s, n): return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
def zscore(s, n): return (s - s.rolling(n).mean()) / s.rolling(n).std()


def true_range(h, l, c):
    pc = c.shift()
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def atr(h, l, c, n=14): return wilder(true_range(h, l, c), n)


def rsi(c, n=14):
    d = c.diff()
    up, dn = wilder(d.clip(lower=0), n), wilder(-d.clip(upper=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def macd(c, fast=12, slow=26, signal=9):
    line = ema(c, fast) - ema(c, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def stochastic(h, l, c, k=14, d=3):
    ll, hh = l.rolling(k).min(), h.rolling(k).max()
    fast = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    return fast, fast.rolling(d).mean()


def williams_r(h, l, c, n=14):
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    return -100 * (hh - c) / (hh - ll).replace(0, np.nan)


def _windows(s, n):
    """(rows, n) view of every complete window, and a helper that puts results back on the index."""
    x = s.values.astype(float)
    if len(x) < n:
        return None, lambda r: pd.Series(np.nan, s.index)
    def back(r):
        out = np.full(len(x), np.nan)
        out[n - 1:] = r
        return pd.Series(out, s.index)
    return sliding_window_view(x, n), back


def cci(h, l, c, n=20):
    tp = (h + l + c) / 3
    w, back = _windows(tp, n)
    mad = back(np.abs(w - w.mean(1, keepdims=True)).mean(1)) if w is not None else back(None)
    return (tp - tp.rolling(n).mean()) / (0.015 * mad)


def adx(h, l, c, n=14):
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    tr = wilder(true_range(h, l, c), n)
    pdi, mdi = 100 * wilder(pdm, n) / tr, 100 * wilder(mdm, n) / tr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return wilder(dx, n), pdi, mdi


def aroon(h, l, n=25):
    wh, back = _windows(h, n + 1)
    wl, _ = _windows(l, n + 1)
    if wh is None:
        return back(None), back(None)
    return back(wh.argmax(1) / n * 100), back(wl.argmin(1) / n * 100)


def tsi(c, r=25, s=13):
    m = c.diff()
    return 100 * ema(ema(m, r), s) / ema(ema(m.abs(), r), s)


def kama(c, n=10, fast=2, slow=30):
    er = (c - c.shift(n)).abs() / c.diff().abs().rolling(n).sum().replace(0, np.nan)
    sc = ((er * (2 / (fast + 1) - 2 / (slow + 1)) + 2 / (slow + 1)) ** 2).values
    cv, out, prev = c.values, np.full(len(c), np.nan), np.nan
    for i in range(len(cv)):
        if sc[i] == sc[i]:
            prev = cv[i] if prev != prev else prev + sc[i] * (cv[i] - prev)
            out[i] = prev
    return pd.Series(out, index=c.index), er


def bollinger(c, n=20, k=2.0):
    m, sd = sma(c, n), c.rolling(n).std()
    return m, m + k * sd, m - k * sd


def keltner(h, l, c, n=20, mult=1.5):
    mid, a = ema(c, n), atr(h, l, c, n)
    return mid, mid + mult * a, mid - mult * a


def donchian(h, l, n=20): return h.rolling(n).max(), l.rolling(n).min()


def ichimoku(h, l):
    """Cloud aligned to today (it uses bars that are 26 days old); the Chikou line is left out because it looks ahead."""
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    return tenkan, kijun, ((tenkan + kijun) / 2).shift(26), ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)


def supertrend(h, l, c, n=10, mult=3.0):
    a, mid, cv = atr(h, l, c, n).values, ((h + l) / 2).values, c.values
    ub, lb = mid + mult * a, mid - mult * a
    fu, fl = ub.copy(), lb.copy()
    direction, line = np.zeros(len(cv)), np.full(len(cv), np.nan)
    for i in range(1, len(cv)):
        if a[i] != a[i]:
            continue
        if fu[i - 1] == fu[i - 1] and not (ub[i] < fu[i - 1] or cv[i - 1] > fu[i - 1]):
            fu[i] = fu[i - 1]
        if fl[i - 1] == fl[i - 1] and not (lb[i] > fl[i - 1] or cv[i - 1] < fl[i - 1]):
            fl[i] = fl[i - 1]
        if fu[i - 1] == fu[i - 1] and cv[i] > fu[i - 1]:
            direction[i] = 1
        elif fl[i - 1] == fl[i - 1] and cv[i] < fl[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1] if direction[i - 1] != 0 else 1
        line[i] = fl[i] if direction[i] > 0 else fu[i]
    return pd.Series(direction, c.index).replace(0, np.nan), pd.Series(line, c.index)


def obv(c, v): return (np.sign(c.diff()).fillna(0) * v).cumsum()


def mfi(h, l, c, v, n=14):
    tp = (h + l + c) / 3
    flow = tp * v
    pos = flow.where(tp > tp.shift(), 0.0).rolling(n).sum()
    neg = flow.where(tp < tp.shift(), 0.0).rolling(n).sum()
    return 100 - 100 / (1 + pos / neg.replace(0, np.nan))


def cmf(h, l, c, v, n=20):
    mult = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    return (mult * v).rolling(n).sum() / v.rolling(n).sum()


def parkinson_vol(h, l, n=20): return np.sqrt((np.log(h / l) ** 2).rolling(n).mean() / (4 * np.log(2)) * 252)


def garman_klass_vol(o, h, l, c, n=20):
    v = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    return np.sqrt(v.rolling(n).mean().clip(lower=0) * 252)


def yang_zhang_vol(o, h, l, c, n=20):
    night, day = np.log(o / c.shift()), np.log(c / o)
    rs = np.log(h / o) * np.log(h / c) + np.log(l / o) * np.log(l / c)
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    var = night.rolling(n).var() + k * day.rolling(n).var() + (1 - k) * rs.rolling(n).mean()
    return np.sqrt(var.clip(lower=0) * 252)


def ulcer_index(c, n=14):
    dd = 100 * (c / c.rolling(n).max() - 1)
    return np.sqrt((dd ** 2).rolling(n).mean())


def rolling_hurst(logp, window=100, max_lag=20):
    """Slope of log(dispersion) on log(lag) inside each window."""
    w, back = _windows(logp, window)
    if w is None:
        return back(None)
    lags = np.arange(2, max_lag + 1)
    tau = np.column_stack([(w[:, k:] - w[:, :-k]).std(1) for k in lags])
    x = np.log(lags) - np.log(lags).mean()
    y = np.log(np.where(tau > 0, tau, np.nan))
    return back((y * x).sum(1) / (x ** 2).sum())


def rolling_trend_stats(logp, n=20):
    t = pd.Series(np.arange(len(logp), dtype=float), index=logp.index)
    corr = logp.rolling(n).corr(t)
    return corr * logp.rolling(n).std() / t.rolling(n).std(), corr ** 2


def fracdiff_ffd(series, d=0.4, thresh=5e-4):
    """Fixed-width fractional differentiation (Lopez de Prado, 2018, ch. 5)."""
    w, k = [1.0], 1
    while True:
        nxt = -w[-1] * (d - k + 1) / k
        if abs(nxt) < thresh:
            break
        w.append(nxt); k += 1
    view, back = _windows(series, len(w))
    return back(view @ np.array(w[::-1])) if view is not None else back(None)
