"""Bond arithmetic for Treasury futures: implied yields, durations, DV01 returns and carry."""
import numpy as np
import pandas as pd

# leg: approximate maturity (years) of the bond that drives the future. Contracts are quoted on a 6% coupon.
MATURITY = {2: 1.9, 5: 4.4, 10: 6.8, 30: 16.0}
LEGS = [2, 5, 10, 30]
COUPON = 0.06


def bond_price(y, n, c=COUPON):
    """Clean price per 100 of a semi-annual bond."""
    y = np.maximum(y, 1e-6)
    v = (1 + y / 2) ** (-2 * n)
    return 100 * (c / y * (1 - v) + v)


def implied_yield(price, n):
    """Yield at which the 6% notional bond is worth the futures price (bisection on whole arrays)."""
    p = np.asarray(price, float)
    lo, hi = np.full(p.shape, 1e-5), np.full(p.shape, 0.25)
    for _ in range(45):
        mid = (lo + hi) / 2
        rich = bond_price(mid, n) > p
        lo, hi = np.where(rich, mid, lo), np.where(rich, hi, mid)
    return np.where(np.isfinite(p), (lo + hi) / 2, np.nan)


def duration(y, n):
    h = 1e-4
    return -(bond_price(y + h, n) - bond_price(y - h, n)) / (2 * h) / bond_price(y, n)


def curve_tables(raw, change, bill):
    """raw: futures prices. change: daily price change of the contract held (no roll gaps). bill: short rate.

    Returns yields (%), P&L of a long position in bp per unit of DV01, carry plus roll-down (bp a year) and duration.
    """
    Y, U, C, D = (pd.DataFrame(index=raw.index) for _ in range(4))
    prev_y, prev_n = bill, 0.25
    for T in LEGS:
        n = MATURITY[T]
        y = pd.Series(implied_yield(raw[T].values, n), raw.index)
        D[T] = duration(y, n)
        Y[T] = 100 * y
        U[T] = change[T] / (raw[T].shift(1) * D[T].shift(1) * 1e-4)       # futures P&L is already in excess of cash
        slope = (y - prev_y) / (n - prev_n)                               # yield lost per year of ageing
        C[T] = ((y - bill) / D[T] + slope) * 1e4
        prev_y, prev_n = y, n
    return Y, U, C, D


def fly_weights(Y, window=756):
    """2s5s10s butterfly that is neutral to the level and slope factors (PCA of yield changes)."""
    d = (Y.diff() * 100).dropna().tail(window)
    if len(d) < 504:
        return None
    _, v = np.linalg.eigh(np.cov(d.values.T))
    v = v[:, ::-1]                                                        # columns: level, slope, curvature, ...
    i2, i5, i10 = (LEGS.index(t) for t in (2, 5, 10))
    try:
        w2, w10 = np.linalg.solve(v[[i2, i10], :2].T, -v[i5, :2])
    except np.linalg.LinAlgError:
        return None
    return pd.Series({2: np.clip(w2, -1.2, 0), 5: 1.0, 10: np.clip(w10, -1.2, 0), 30: 0.0})
