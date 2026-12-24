"""From Morningstar statements to four score families. Equal weights everywhere; nothing is fitted."""
import numpy as np
import pandas as pd

FINANCIALS = 103                                             # Morningstar sector code for banks, insurers, brokers

FAMILIES = {   # +1: more is better, -1: less is better
    "Quality": {"gross_prof": 1, "oper_prof": 1, "cash_prof": 1, "roa": 1, "roe": 1, "accruals": -1, "leverage": -1},
    "Value": {"earn_yield": 1, "fcf_yield": 1, "book_price": 1},
    "Improvement": {"rev_growth": 1, "d_gross": 1, "d_roa": 1},
    "Discipline": {"asset_growth": -1, "share_growth": -1}}
STRATEGIES = {
    "fundamentals": (["Quality", "Value", "Improvement", "Discipline"], 3),        # strength AND price: the main strategy
    "strongest": (["Quality", "Improvement"], 2),                                   # ignores the price paid
    "quality": (["Quality"], 1), "value": (["Value"], 1), "improvement": (["Improvement"], 1), "discipline": (["Discipline"], 1)}


def num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) and v != 0 else np.nan
    except Exception:
        return np.nan


def ratio(a, b, positive=True):
    return a / b if np.isfinite(a) and np.isfinite(b) and (b > 0 if positive else b != 0) else np.nan


def snapshot(f):
    """Raw accounting numbers as Morningstar publishes them on this day (point in time)."""
    inc, bal, cf = (getattr(f.financial_statements, k) for k in ("income_statement", "balance_sheet", "cash_flow_statement"))
    ttm = lambda field: num(field.twelve_months)
    s = dict(sector=int(f.asset_classification.morningstar_sector_code or 0), cap=num(f.market_cap),
             rev=ttm(inc.total_revenue), gp=ttm(inc.gross_profit), cogs=ttm(inc.cost_of_revenue), ebit=ttm(inc.operating_income),
             ni=ttm(inc.net_income_common_stockholders), cfo=ttm(cf.operating_cash_flow), capex=ttm(cf.capital_expenditure),
             assets=num(bal.total_assets.value), equity=num(bal.stockholders_equity.value), debt=num(bal.long_term_debt.value),
             shares=num(f.earning_reports.diluted_average_shares.three_months))
    if not np.isfinite(s["gp"]):
        s["gp"] = s["rev"] - s["cogs"]
    return s


def ratios(now, ago):
    """All fifteen ratios. 'ago' is the snapshot taken four quarters earlier (may be missing)."""
    ago = ago or {}
    old = lambda k: ago.get(k, np.nan)
    bank = now["sector"] == FINANCIALS
    na = lambda v: np.nan if bank else v                     # these ratios mean little for banks and insurers
    cap = now["cap"] if now["cap"] > 1e9 else np.nan
    A = now["assets"]
    capex = abs(now["capex"]) if np.isfinite(now["capex"]) else 0.0
    return dict(sector=now["sector"],
        gross_prof=na(ratio(now["gp"], A)), oper_prof=na(ratio(now["ebit"], A)), cash_prof=na(ratio(now["cfo"], A)),
        roa=ratio(now["ni"], A), roe=ratio(now["ni"], now["equity"]) if bank else np.nan,
        accruals=na(ratio(now["ni"] - now["cfo"], A)), leverage=na(ratio(now["debt"], A)),
        earn_yield=ratio(now["ni"], cap), fcf_yield=na(ratio(now["cfo"] - capex, cap)),
        book_price=ratio(now["equity"], cap) if now["equity"] > 0 else np.nan,
        rev_growth=ratio(now["rev"], old("rev")) - 1,
        d_gross=na(ratio(now["gp"], A) - ratio(old("gp"), old("assets"))), d_roa=ratio(now["ni"], A) - ratio(old("ni"), old("assets")),
        asset_growth=ratio(A, old("assets")) - 1, share_growth=ratio(now["shares"], old("shares")) - 1)


def rank01(x):
    """Percentile rank centred on zero."""
    n = x.count()
    return x.rank(pct=True) - (n + 1) / (2 * max(n, 1))


def score(table, strategy):
    """table: one row per company with the ratios and its sector. Returns one number per company, best first."""
    ranks = {}
    for parts in FAMILIES.values():
        for col in parts:
            g = table.groupby("sector")[col]
            inside = g.transform(rank01)                     # compare a bank with banks, a utility with utilities
            ranks[col] = inside.where(g.transform("count") >= 5, rank01(table[col]))
    fam = {}
    for name, parts in FAMILIES.items():
        m = pd.DataFrame({c: sign * ranks[c] for c, sign in parts.items()})
        fam[name] = rank01(m.mean(axis=1).where(m.notna().sum(axis=1) >= 2))
    cols, need = STRATEGIES[strategy]
    m = pd.DataFrame(fam)[cols]
    return rank01(m.fillna(0).mean(axis=1).where(m.notna().sum(axis=1) >= need)).dropna().sort_values(ascending=False)


def choose(scores, held, n_hold, sell_rank):
    """Buy the best n_hold, but keep a current holding until it falls below sell_rank. This cuts trading."""
    top = list(scores.index)
    keep = [t for t in top[:sell_rank] if t in held][:n_hold]
    return keep + [t for t in top if t not in keep][:n_hold - len(keep)]
