"""Nine strategies rebuilt on liquid ETFs. Each returns a table of notional weights (rows = days, columns = tickers).

A row uses closes up to and including its own day; the portfolio trades it at the next open.
"""
import numpy as np
import pandas as pd

INDEX = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD"]
COMMODITY = ["GLD", "SLV", "USO", "UNG", "DBA", "CPER", "CORN"]
OTHER = ["IWD", "IWF", "QUAL", "SHY", "HYG", "IEI", "MNA", "VIXY", "PBP"]
ETFS = list(dict.fromkeys(INDEX + COMMODITY + OTHER))


def _band(target, full, width=0.20):
    """Keep the old position until the target has moved by 20% of a full position."""
    cur, out = 0.0, np.zeros(len(target))
    for i, (x, f) in enumerate(zip(np.nan_to_num(target.values), np.nan_to_num(full.values))):
        if abs(x - cur) > width * f or (x == 0 and cur != 0):
            cur = x
        out[i] = cur
    return pd.Series(out, target.index)


def _monthly(w):
    """Hold month-end weights through the following month."""
    month = pd.Series(w.index.month, w.index)
    return w.where(month.ne(month.shift(-1)), np.nan).ffill()


def build(px, vix, cash):
    """px: adjusted closes. vix: index level. cash: daily short rate. Returns {strategy: weights}."""
    r = px.pct_change(fill_method=None)
    ex = r.sub(cash, axis=0)
    ann = 252 ** .5
    W = {}

    # Lab 1 - index allocation: inverse volatility, only assets with a positive 12-month excess return
    v, m = ex[INDEX].rolling(63).std(), ex[INDEX].rolling(252, min_periods=250).sum()
    w = 1 / v.where(m.notna())
    W["Index allocation"] = _monthly(w.div(w.sum(axis=1), axis=0).clip(upper=.35).where(m > 0, 0.0))

    # Lab 2 - technical trend: seven votes on SPY
    p = px["SPY"]
    e = lambda n: p.ewm(span=n).mean()
    macd = e(12) - e(26)
    vote = (np.sign(e(10) - e(50)) + np.sign(macd - macd.ewm(span=9).mean()) + np.sign(p / p.shift(126) - 1) + np.sign(p - p.rolling(200).mean())
            + np.sign(p.rolling(20).mean() - p.rolling(100).mean()) + np.sign(p - (p.rolling(55).max() + p.rolling(55).min()) / 2) + np.sign(p / p.shift(63) - 1))
    size = (.15 / (ex["SPY"].ewm(halflife=21).std() * ann)).clip(upper=1.5)
    W["Technical trend"] = _band(np.sign(vote) * size, size).to_frame("SPY")

    # Lab 5 - commodity trend: 12-month sign, 10% risk per market
    c = r[COMMODITY]
    u = (.10 / (np.sqrt((c ** 2).ewm(span=60, min_periods=60).mean()) * ann)).clip(upper=3)
    w = (np.sign(c.rolling(250, min_periods=240).sum()) * u).rolling(5).mean()
    W["Commodity trend"] = _monthly(w.div(w.notna().sum(axis=1).clip(lower=1), axis=0) * 2.5)

    # Lab 6 - fundamentals: value and quality funds against their benchmarks
    w = pd.DataFrame(0.0, px.index, ["IWD", "IWF", "QUAL", "SPY"])
    has = px["QUAL"].notna()
    w["IWD"], w["IWF"] = np.where(has, .5, 1.0), np.where(has, -.5, -1.0)
    w["QUAL"], w["SPY"] = np.where(has, .5, 0.0), np.where(has, -.5, 0.0)
    W["Fundamentals"] = w

    # Lab 8 - yield curve: DV01-neutral SHY against IEF, steered by the policy rate (falling rates favour steepeners)
    bill = cash * 252
    sig = -np.tanh((bill - bill.shift(126)) * 1e4 / 75)
    st = 7.5 / 1.9 * ex["SHY"] - ex["IEF"]                               # return of the steepener per unit of IEF
    n = (.05 / (st.ewm(halflife=42, min_periods=120).std() * ann)).clip(upper=1.0)
    n = _band(sig * n, n)
    W["Yield curve"] = pd.DataFrame({"SHY": 7.5 / 1.9 * n, "IEF": -n}) / 2

    # Lab 9 - structured product: a listed buy-write fund stands in for the buffered note
    W["Structured product"] = pd.DataFrame({"PBP": 1.0}, px.index)

    # Lab 10 - credit premium with a stress exit
    hy = r["HYG"] - .8 * r["IEI"] - .2 * cash
    long_run = vix.rolling(252, min_periods=60).median() * 1.10
    calm = ((vix / np.sqrt(.6 * vix ** 2 + .4 * long_run ** 2)).rolling(5).mean() < 1).astype(float)
    full = (.05 / (hy.ewm(halflife=42, min_periods=60).std() * ann)).clip(upper=2)
    n = _band(calm * full, full)
    W["Credit premium"] = pd.DataFrame({"HYG": n, "IEI": -.8 * n})

    # Lab 11 - merger arbitrage: a listed merger fund with its market exposure hedged
    W["Merger arbitrage"] = pd.DataFrame({"MNA": 1.0, "SPY": -.15}, px.index)

    # Lab 13 - volatility premium: a small short position in short-dated VIX futures, beta-hedged with a short in SPY
    W["Volatility premium"] = pd.DataFrame({"VIXY": -.20, "SPY": -.60}, px.index)

    out = {}
    for k, w in W.items():                                               # no weight before the fund itself trades
        out[k] = w.where(px[w.columns].notna(), 0.0).fillna(0.0)
    return out


def sleeve_returns(W, px, cash, bps=5.0):
    """Excess return of every sleeve after costs. Decided at close t, earning from t+2, as in the notebook."""
    r = px.pct_change(fill_method=None).fillna(0.0).sub(cash, axis=0)
    out = {}
    for k, w in W.items():
        held = w.shift(2).fillna(0.0)
        out[k] = (held * r[w.columns]).sum(axis=1) - held.diff().abs().sum(axis=1) * bps / 1e4
        live = w.abs().sum(axis=1) > 0
        if live.any():
            out[k][: live.idxmax()] = np.nan
    return pd.DataFrame(out)
