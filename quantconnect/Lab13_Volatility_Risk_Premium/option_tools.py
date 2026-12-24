"""Black-Scholes, monthly expiries and contract picking from the daily SPY option chain."""
from AlgorithmImports import *
import numpy as np
from scipy.stats import norm


def bs_price(S, K, T, r, sigma, cp):
    """cp = +1 call, -1 put."""
    if T <= 0 or sigma <= 0:
        return max(cp * (S - K), 0.0)
    sd = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + r * T) / sd + sd / 2
    return float(cp * (S * norm.cdf(cp * d1) - K * np.exp(-r * T) * norm.cdf(cp * (d1 - sd))))


def bs_delta(S, K, T, r, sigma, cp):
    if T <= 0 or sigma <= 0:
        return float(cp * (S > K) if cp > 0 else -(S < K))
    sd = sigma * np.sqrt(T)
    return float(cp * norm.cdf(cp * ((np.log(S / K) + r * T) / sd + sd / 2)))


def third_friday(year, month):
    first = datetime(year, month, 1)
    return first + timedelta(days=(4 - first.weekday()) % 7 + 14)


def monthly_expiry(chain, today):
    """The next standard monthly expiry in the chain, at least 18 days away. Handles Good Fridays (Thursday) and
    the Saturday dates used until early 2015."""
    dates = sorted({c.expiry for c in chain})
    for k in range(0, 4):
        y, m = divmod(today.year * 12 + today.month - 1 + k, 12)
        tf = third_friday(y, m + 1)
        near = [d for d in dates if abs((d.replace(hour=0, minute=0) - tf).days) <= 1 and (d - today).days >= 18]
        if near:
            return min(near, key=lambda d: abs((d - tf).total_seconds()))
    return None


def quotes(chain, expiry):
    """Contracts of one expiry with a usable implied volatility: (right, strike) -> contract."""
    out = {}
    for c in chain:
        if c.expiry == expiry and 0.03 < float(c.implied_volatility) < 2.0:
            out[1 if c.right == OptionRight.CALL else -1, float(c.strike)] = c
    return out


def by_strike(q, cp, strike):
    keys = [k for s, k in q if s == cp]
    return q[cp, min(keys, key=lambda k: abs(k - strike))] if keys else None


def by_delta(q, cp, target, S, T, r):
    """Contract whose absolute delta is closest to the target."""
    best, gap = None, 9.0
    for (s, k), c in q.items():
        if s == cp:
            g = abs(abs(bs_delta(S, k, T, r, float(c.implied_volatility), cp)) - target)
            if g < gap:
                best, gap = c, g
    return best


def implied_vol(price, S, K, T, r, cp):
    """Bisection on the Black-Scholes price; NaN when the quote is below intrinsic value."""
    if price <= max(cp * (S - K * np.exp(-r * T)), 0) or T <= 0:
        return float("nan")
    lo, hi = 0.005, 4.0
    for _ in range(45):
        mid = (lo + hi) / 2
        if bs_price(S, K, T, r, mid, cp) > price:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2
