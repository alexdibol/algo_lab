"""The investment committee as deterministic rules.

The notebook lets Claude agents fill these roles and ships this exact rule-based stand-in for runs without
an API key. A backtest must not call a language model that already knows the history, so the rules are used.
"""
import numpy as np
from config import CLASSES, MAX_EQUITY, UNIVERSE


def _clean(tilts, risk, conf):
    return ({c: float(np.clip(tilts.get(c, 0), -1, 1)) for c in CLASSES}, float(np.clip(risk, .5, 1.25)), float(np.clip(conf, 0, 1)))


def decide(ret_12m, ml_score, ic, macro, probs):
    """All arguments are known at the close. Returns class tilts, risk multiplier, equity cap, confidence."""
    nz = lambda v: 0.0 if v is None or not np.isfinite(v) else float(v)
    stress = float(probs[-1])
    by_class = lambda s: {c: float(np.mean([nz(s.get(t)) for t in UNIVERSE if UNIVERSE[t] == c])) for c in CLASSES}

    # Macro strategist: volatility, term structure and credit set the appetite for risk
    s = -0.4 * nz(macro["vix_z"]) - 5 * nz(macro["vix_term"]) + 0.2 * 100 * nz(macro["credit_21"])
    e = float(np.tanh(s))
    views = [_clean({"us_equity": e, "intl_equity": .7 * e, "bonds": -.5 * e, "gold": .3 * max(-e, 0)}, 1 + .2 * e, .4 + .3 * abs(e))]
    # Quant researcher: trend plus the machine-learning score, trusted in proportion to its realised skill
    mom, ml, skill = by_class(ret_12m), by_class(ml_score), min(max(ic, 0) / 0.05, 1.5)
    views.append(_clean({c: np.tanh(.6 * mom[c] * 100 / 20 + .6 * skill * ml[c]) for c in CLASSES}, 1.0, .5))
    # Risk officer: leans against the stress regime
    views.append(_clean({"us_equity": -stress, "intl_equity": -stress, "bonds": .5 * stress, "gold": .3 * stress},
                        1.1 - .6 * stress - .1 * max(nz(macro["vix_z"]), 0), .6))
    # Chief investment officer: confidence-weighted average; the risk officer can veto risk
    w = np.array([v[2] for v in views]) + 1e-9
    tilts = {c: float(np.dot(w, [v[0][c] for v in views]) / w.sum()) for c in CLASSES}
    return dict(tilts=tilts, risk=min(views[2][1], float(np.mean([v[1] for v in views]))),
                cap=float(np.clip(MAX_EQUITY - .4 * stress, .2, .8)), confidence=float(w.mean()))
