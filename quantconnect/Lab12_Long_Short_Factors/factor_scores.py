"""Characteristics, style scores and factor-neutral weights for one month-end."""
import numpy as np
import pandas as pd

FINANCIALS = 103


def xrank(s):
    """Rank to [-1, 1]; missing stays missing."""
    n = s.count()
    return 2 * (s.rank() - 0.5) / n - 1 if n else s


def num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) and v != 0 else np.nan
    except Exception:
        return np.nan


def price_characteristics(px, spy):
    """px: adjusted closes (rows = days), last row = signal date. Uses up to five years of history."""
    r = px.pct_change(fill_method=None)
    y, m = r.iloc[-252:], spy.pct_change(fill_method=None).iloc[-252:]
    ok = y.count() >= 200
    y0, mc = y.fillna(0.0), m - m.mean()
    b = (y0.sub(y0.mean()).mul(mc, axis=0)).sum() / (mc ** 2).sum()
    a = y0.mean() - b * m.mean()
    e = y0 - a - pd.DataFrame(np.outer(m, b), y0.index, y0.columns)              # market-model residuals
    lag = lambda k: px.iloc[-1 - k] if len(px) > k else pd.Series(np.nan, px.columns)
    c = pd.DataFrame({
        "mom_12_1": lag(21) / lag(252) - 1, "mom_6_1": lag(21) / lag(126) - 1,
        "resid_mom": (e + a).iloc[:-21].sum() / (e.std() * np.sqrt(231) + 1e-9),
        "high_52w": px.iloc[-1] / px.iloc[-252:].max(),
        "reversal_1m": -(lag(0) / lag(21) - 1), "lt_reversal": -(lag(252) / lag(1260) - 1),
        "low_beta": -b, "low_vol": -y0.iloc[-63:].std(), "low_ivol": -e.std(),
        "low_max": -pd.Series(np.sort(y0.iloc[-21:].values, axis=0)[-5:].mean(0), y0.columns)})
    c["beta"] = 0.6 * b + 0.4                                                    # shrink towards one
    return c[ok & px.iloc[-1].notna()]


def accounting(f):
    """Point-in-time Morningstar numbers for one company."""
    inc, bal, cf = (getattr(f.financial_statements, k) for k in ("income_statement", "balance_sheet", "cash_flow_statement"))
    me, be, ta = num(f.market_cap), num(bal.stockholders_equity.value), num(bal.total_assets.value)
    ni, op = num(inc.net_income_common_stockholders.twelve_months), num(inc.operating_income.twelve_months)
    cfo = num(cf.operating_cash_flow.twelve_months)
    return {"sector": int(f.asset_classification.morningstar_sector_code or 0), "log_cap": np.log(me) if me > 0 else np.nan,
            "book_to_market": be / me, "earnings_yield": ni / me, "cash_yield": cfo / me,
            "op_profit_assets": (op if np.isfinite(op) else ni) / ta, "roe": ni / be if be > 0.02 * ta else np.nan,
            "low_accruals": (cfo - ni) / ta, "low_asset_growth": -num(f.operation_ratios.total_assets_growth.one_year),
            "small_size": -np.log(me) if me > 0 else np.nan}


STYLES = {
    "momentum": ["mom_12_1", "mom_6_1", "resid_mom", "high_52w"], "defensive": ["low_beta", "low_vol", "low_ivol", "low_max"],
    "reversal": ["reversal_1m"], "value": ["book_to_market", "earnings_yield", "cash_yield"],
    "quality": ["op_profit_assets", "roe", "low_accruals"], "investment": ["low_asset_growth"], "size": ["small_size"],
    "value_proxy": ["lt_reversal"]}
COMPOSITES = {"five_style": ["value", "momentum", "quality", "investment", "size"],      # with accounts (main strategy)
              "price": ["momentum", "value_proxy", "defensive", "reversal"]}             # price-only composite


def composite(table, name):
    ranks = {k: xrank(table[k]) for keys in STYLES.values() for k in keys if k in table}
    style = {s: xrank(sum(ranks[k].fillna(0) for k in keys if k in ranks)) for s, keys in STYLES.items()}
    if name in style:
        return style[name]
    return xrank(sum(style[s].fillna(0) for s in COMPOSITES[name]))


def neutral_weights(score, table, n_side, cap):
    """$1 long and $1 short that follow the score after removing beta, size and sector (least-squares projection).

    The notebook holds every index member. Free accounts have an order budget, so only the n_side strongest
    names of each side are used and the projection is repeated on that shorter list.
    """
    s = score.reindex(table.index).dropna()
    s = s[table.loc[s.index, ["beta", "log_cap"]].notna().all(axis=1)]

    def controls(ix):
        t = table.loc[ix]
        size = t["log_cap"] - t["log_cap"].mean()
        cols = [np.ones(len(ix)), t["beta"].values, size.values]
        cols += [(t["sector"] == k).astype(float).values for k in sorted(t["sector"].unique())[:-1]]
        q, rr = np.linalg.qr(np.column_stack(cols))
        return q[:, np.abs(np.diag(rr)) > 1e-8]

    q = controls(s.index)
    w = pd.Series(s.values - q @ (q.T @ s.values), s.index)
    pick = w.sort_values().index
    if len(pick) > 2 * n_side:
        pick = pick[:n_side].append(pick[-n_side:])
    w, q = w[pick], controls(pick)
    x = w.values
    for _ in range(25):
        x = x - q @ (q.T @ x)
        x = x * 2 / np.abs(x).sum()
        if np.abs(x).max() <= cap * 1.02:
            break
        x = np.clip(x, -cap, cap)
    x = x - q @ (q.T @ x)
    return pd.Series(x * 2 / np.abs(x).sum(), pick)
