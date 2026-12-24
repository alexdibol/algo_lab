"""The five shapes of profit the selector may hold, and what each is worth under a volatility forecast."""
import numpy as np
from option_tools import bs_price, by_delta, by_strike

C, P = 1, -1
# idx: index exposure per unit of wealth. legs: (right, quantity, how to pick the strike, value)
MENU = {
    "Index": (1, []),
    "Covered call 30d": (1, [(C, -1, "delta", .30)]),
    "Cash-secured put": (0, [(P, -1, "atm", 1.0)]),
    "Collar": (1, [(P, 1, "delta", .25), (C, -1, "delta", .25)]),
    "Put-spread collar": (1, [(P, 1, "delta", .35), (P, -1, "delta", .10), (C, -1, "delta", .25)])}
RISK_AVERSION, EQUITY_PREMIUM = 3.0, 0.05
OPTION_COST = 0.03                                        # half-spread: 3% of implied volatility times vega (notebook setting)


def build(name, q, S, T, r):
    """Pick the listed contracts of a structure. Returns None when a leg cannot be found."""
    idx, spec = MENU[name]
    legs = []
    for cp, qty, how, x in spec:
        c = by_strike(q, cp, S * x) if how == "atm" else by_delta(q, cp, x, S, T, r)
        if c is None or c.symbol in [l["symbol"] for l in legs]:
            return None
        iv, k = float(c.implied_volatility), float(c.strike)
        vega = (bs_price(S, k, T, r, iv + .005, cp) - bs_price(S, k, T, r, iv - .005, cp)) / .01
        legs.append(dict(symbol=c.symbol, cp=cp, qty=qty, strike=k, price=bs_price(S, k, T, r, iv, cp), cost=vega * iv * OPTION_COST))
    return dict(name=name, idx=idx, legs=legs)


def certainty_equivalent(st, S, T, r, q_yield, sigma, shocks):
    """Annual certainty equivalent of a structure if volatility is sigma. shocks: standardised past monthly returns."""
    x = np.exp(sigma * np.sqrt(T) * shocks)
    ST = S * x * np.exp((r - q_yield + EQUITY_PREMIUM) * T) / x.mean()
    y = st["idx"] * (ST - S * np.exp((r - q_yield) * T))
    for l in st["legs"]:
        y = y + l["qty"] * (np.maximum(l["cp"] * (ST - l["strike"]), 0) - l["price"] * np.exp(r * T)) - abs(l["qty"]) * l["cost"]
    w = np.maximum(1 + y / S, .02)
    g = RISK_AVERSION
    return float((np.mean(w ** (1 - g)) ** (1 / (1 - g)) - 1) / T)
