# ==============================================================================
# ALGO TRADING LABS
# Laboratory 01: AEGIS, regime-aware machine-learning index allocation
# Implementation V4.1: the trading logic of the working V4 file, unchanged
# Source notebook: AEGIS_Agentic_Index_Strategy.ipynb
# Data: US ETFs, VIX index, LEAN's built-in policy rate
# Libraries: listed in section F
# Approximation: VIX3M is estimated from VIX; Treasury yield moves are inferred from IEF
# Approximation: the Claude committee is a set of fixed rules
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class

# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab01Aegis(QCAlgorithm):

  def initialize(self):
    self.report = LabReport(self)  # the first message says which file is running
    versions = _load_scientific_libraries()
    _initialize_constants()
    self.set_start_date(*BACKTEST_START)
    self.set_end_date(*BACKTEST_END)
    self.set_cash(INITIAL_CAPITAL)
    self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
    self.settings.seed_initial_prices = True
    # Default: every ten trading sessions. Project parameters may override it.
    self.every = int(self.get_parameter("rebalance_days", REBALANCE_DAYS))
    if self.every < 1:
      raise ValueError("rebalance_days must be positive")

    self.symbols = {t: self.add_equity(t, Resolution.DAILY).symbol for t in TICKERS + CREDIT}
    vix = self.add_index("VIX", Resolution.DAILY).symbol
    start = datetime(*HISTORY_START)
    self.prices = PriceStore(self, self.symbols, start, ("open", "high", "low", "close"))
    self.vix = PriceStore(self, {"VIX": vix}, start)
    self.set_benchmark(self.symbols["SPY"])

    self.regime, self.alpha_engine, self.allocator = RegimeModel(), AlphaModel(), Allocator()
    self.executor = Executor(self, self.report)
    self.last_data_date = None
    self.desk, self.desk_month, self.months, self.count, self.equity = None, None, -1, 0, []

    self.train(self.date_rules.month_start("SPY"), self.time_rules.at(6, 0), self.retrain)
    self.schedule.on(self.date_rules.every_day("SPY"), self.time_rules.at(8, 0), self.trade)
    self.report.ready("SPY", versions)

  # --- data
  def snapshot(self, rows=None):
    self.prices.update(); self.vix.update()
    self.prices.trim(STORE_ROWS); self.vix.trim(STORE_ROWS)
    o, h, l, c = (self.prices.frame(f) for f in ("open", "high", "low", "close"))
    good = c.notna().all(axis=1)
    o, h, l, c = (x[good] if rows is None else x[good].iloc[-rows:] for x in (o, h, l, c))
    vix = self.vix.frame()["VIX"].reindex(c.index).ffill()
    rate = pd.Series([self.risk_free_interest_rate_model.get_interest_rate(d.to_pydatetime()) for d in c.index], c.index)
    macro = macro_features(c, vix, rate)
    if len(c):
      self.last_data_date = c.index[-1]
    return o, h, l, c, macro

  # --- learning (runs in QuantConnect's training slot)
  def retrain(self):
    if self.executor.stopped:
      return
    self.months += 1
    need_ml = self.months % RETRAIN_MONTHS == 0 or not self.alpha_engine.ready
    need_hmm = self.months % HMM_REFIT_MONTHS == 0 or self.regime.model is None
    if not (need_ml or need_hmm):
      return
    o, h, l, c, macro = self.snapshot()
    if c.empty:
      return
    cutoff = c.index[-1] - pd.DateOffset(years=TRAIN_YEARS)
    if need_hmm:
      obs = RegimeModel.observations(np.log(c["SPY"]).diff(), macro)
      obs = obs.loc[obs.index >= cutoff]
      if len(obs) >= HMM_MIN_OBS:
        self.report.count("HMM fits" if self.regime.fit(obs) else "HMM fits failed")
    if need_ml:
      feats, _, y = asset_features(o, h, l, c)
      panel = long_panel(feats, macro.loc[macro.index >= cutoff])
      ok = self.alpha_engine.fit(panel, y.loc[y.index >= cutoff])
      self.report.count("ML fits" if ok else "ML fits skipped (too little data)")
      if self.months % 12 == 0:
        self.report.note(f"model refit: {ok}, training cutoff {cutoff.date()}, data through {c.index[-1].date()}")

  # --- decision before the open, orders at the open
  def trade(self):
    self.equity.append(float(self.portfolio.total_portfolio_value))
    self.count += 1
    if self.executor.halted:
      return
    if (self.count - 1) % self.every:
      return
    o, h, l, c, macro = self.snapshot(rows=1100)
    if len(c) < 300:
      return
    obs = RegimeModel.observations(np.log(c["SPY"]).diff(), macro)
    probs = self.regime.filter(obs.tail(504))
    ic = self.alpha_engine.update_ic(c)
    score = None
    if self.alpha_engine.ready:
      feats, _, _ = asset_features(*(x.tail(520) for x in (o, h, l, c)))
      score = self.alpha_engine.predict(long_panel(feats, macro.tail(520), rows=1))
    if self.desk is None or self.time.month != self.desk_month:  # the committee meets once a month
      ret12 = np.log(c.iloc[-1] / c.iloc[-253]).to_dict()
      self.desk = decide(ret12, {} if score is None else score.to_dict(), ic, macro.iloc[-1], probs)
      self.desk_month = self.time.month

    cov, half = covariance(c[TICKERS].pct_change().iloc[1:])
    mu = expected_returns(cov, score, ic, self.desk)
    value = self.equity[-1]
    held = np.array([self.portfolio[self.symbols[t]].holdings_value / value for t in TICKERS], float)
    held = held if held.sum() > 0.05 else np.array([W_REF[t] for t in TICKERS])  # start from the reference book
    drawdown = value / max(self.equity[-DD_WINDOW:]) - 1
    w = self.allocator.solve(mu, half, held, probs, self.desk, drawdown)
    self.report.count("optimizations" if self.allocator.solved else "optimizer failures (book kept)")
    if not self.portfolio.invested or 0.5 * np.abs(w - held).sum() >= NO_TRADE_BAND:
      self.executor.rebalance({self.symbols[t]: 0.99 * x if x > 0.002 else 0.0 for t, x in zip(TICKERS, w)}, "AEGIS")
    self.plot("Regime", "P(stress)", float(probs[-1]))
    self.plot("Skill", "Trailing rank IC", ic)
    self.plot("Weights", "Equity", float(sum(x for t, x in zip(TICKERS, w) if "equity" in UNIVERSE[t])))

  def on_end_of_algorithm(self):
    self.report.finish(f"LAST DATA {self.last_data_date}")

  def on_order_event(self, event):
    self.report.on_order(event)

# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 01",
    "name": "AEGIS index allocation",
    "version": "V4.1",
    "trading": "every 10 sessions",
    "training": "LightGBM + Ridge every 3 months, HMM every 6",
    "window": "rolling 8 years",
    "universe": "10 index ETFs + HYG, LQD as signals",
    "data": "ETF daily bars, VIX, policy rate"}
BACKTEST_START = (2011, 1, 3)
BACKTEST_END = (2025, 12, 31)
INITIAL_CAPITAL = 1_000_000
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
MIN_TRADE = 0.004  # smallest trade, as a share of equity
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
UNIVERSE = {  # ticker: asset class
  "SPY": "us_equity", "QQQ": "us_equity", "IWM": "us_equity", "DIA": "us_equity",
  "EFA": "intl_equity", "EEM": "intl_equity", "TLT": "bonds", "IEF": "bonds", "GLD": "gold", "BIL": "cash"}
CREDIT = ["HYG", "LQD"]  # read for signals, never traded
TICKERS = list(UNIVERSE)
CASH = "BIL"
RISKY = [t for t in TICKERS if t != CASH]
CLASSES = ["us_equity", "intl_equity", "bonds", "gold"]
W_REF = {"SPY": .20, "QQQ": .10, "IWM": .05, "DIA": .05, "EFA": .08, "EEM": .05,
     "TLT": .12, "IEF": .18, "GLD": .10, "BIL": .07}  # Black-Litterman reference portfolio
HISTORY_START = (2007, 6, 1)  # BIL starts trading in mid-2007
HORIZON, EMBARGO = 5, 5  # forecast horizon and extra purge gap, trading days
MIN_TRAIN_DAYS, DECAY_HALFLIFE = 756, 504
RETRAIN_MONTHS, HMM_REFIT_MONTHS = 3, 6
TRAIN_YEARS = 8
FEATURE_WARMUP_DAYS = 756
STORE_ROWS = TRAIN_YEARS * 260 + FEATURE_WARMUP_DAYS + 30
REBALANCE_DAYS = 10
SEEDS, RIDGE_BLEND = (7, 21, 42), 0.30
HMM_STATES, HMM_MIN_OBS = 3, 504
COV_LOOKBACK, EWMA_LAMBDA, COV_BLEND = 252, 0.94, 0.5
BL_TAU, BL_DELTA, REGIME_GAMMA_MULT = 0.05, 2.5, 2.0
TARGET_VOL = 0.10
REGIME_VOL_SCALE = (1.15, 1.00, 0.60)  # calm / mid / stress
MAX_WEIGHT, MAX_EQUITY = 0.35, 0.80
DD_SOFT, DD_HARD, DD_FLOOR, DD_WINDOW = -0.08, -0.20, 0.40, 126
RISK_SCALE_BOUNDS = (0.40, 1.25)
TC_BPS, TURNOVER_AVERSION, NO_TRADE_BAND = 3.0, 2.0, 0.01
AGENT_VIEW_IC = 0.03

# ---- F  DEFERRED SCIENTIFIC LIBRARIES

def _load_scientific_libraries():
  """Import inside initialize() and name the library that fails. Returns the versions for the log."""
  global np, pd, multivariate_normal, GaussianHMM, lgb, Ridge, StandardScaler, LedoitWolf, cp
  step = ""
  try:
    step = "NumPy"
    import numpy as np
    step = "Pandas"
    import pandas as pd
    step = "SciPy"
    from scipy.stats import multivariate_normal
    step = "hmmlearn"
    from hmmlearn.hmm import GaussianHMM
    step = "LightGBM"
    import lightgbm as lgb
    step = "scikit-learn"
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.covariance import LedoitWolf
    step = "CVXPY"
    import cvxpy as cp
  except Exception as exc:
    raise RuntimeError(f"{step} dependency failed: {exc}") from exc
  import importlib
  return [f"{m} {importlib.import_module(m).__version__}" for m in ("numpy", "pandas", "scipy", "hmmlearn", "lightgbm", "sklearn", "cvxpy")]

def _initialize_constants():
  """Values that need a scientific library or a LEAN class, so they cannot be set while the file is being imported."""
  global SQ252, REF, EQ
  SQ252 = np.sqrt(252)
  REF = np.array([W_REF[t] for t in TICKERS])
  EQ = np.array([UNIVERSE[t] in ("us_equity", "intl_equity") for t in TICKERS], float)

# ---- G  FEATURES
# Asset, cross-sectional and macro features. Nothing here looks past the last row it is given.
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
  return f, fwd, (fwd / (vol_d * np.sqrt(HORIZON))).replace([np.inf, -np.inf], np.nan)

def macro_features(c, vix, rate):
  """rate: annual short rate from LEAN's built-in risk-free model.
  Yield moves are inferred from IEF (duration about 7.5) because the core feed has no yield index."""
  lr = np.log(c).diff()
  ief, spy = lr["IEF"], lr["SPY"]
  dy10 = -(ief - rate.shift(1) / 252) / 7.5 * 100  # daily change of the 10-year area, in % points
  m = pd.DataFrame(index=c.index)
  m["vix_z"] = (vix - vix.rolling(252).mean()) / vix.rolling(252).std()
  m["vix_term"] = synthetic_term(vix)
  m["vix_chg_5"] = np.log(vix / vix.shift(5))
  m["tnx_chg_21"] = dy10.rolling(21).sum()
  curve = dy10.cumsum() - 100 * rate  # slope up to a constant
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

# ---- H  REGIME MODEL
# Three-state Gaussian HMM. Probabilities come from the forward filter only, so no hindsight leaks in.

class RegimeModel:
  def __init__(self):
    self.model = None

  @staticmethod
  def observations(spy_ret, macro):
    """SPY return, log realised volatility, volatility term structure, one-month credit momentum."""
    x = macro[["vix_term", "credit_21"]].fillna(0.0)
    x.insert(0, "log_rvol", np.log(macro["spy_vol_21"].clip(lower=0.01)))
    x.insert(0, "spy_ret", spy_ret)
    return x.dropna()

  def fit(self, obs):
    mu, sd = obs.mean().values, obs.std().replace(0, 1).values
    z = (obs.values - mu) / sd
    best, score = None, -np.inf
    for seed in (0, 1, 2):
      m = GaussianHMM(HMM_STATES, covariance_type="full", n_iter=200, tol=1e-4, random_state=seed, min_covar=1e-3)
      try:
        m.fit(z)
        s = m.score(z)
      except Exception:
        continue
      if np.isfinite(s) and s > score:
        best, score = m, s
    if best is not None:
      self.model, self.order = best, np.argsort(best.means_[:, 1])  # calm -> stress by volatility
      self.mu, self.sd = mu, sd
      return True
    return False

  def filter(self, obs):
    """P(state today | data up to today) for the last row: calm, mid, stress."""
    if self.model is None or len(obs) == 0:
      return np.full(HMM_STATES, 1 / HMM_STATES)
    z = (obs.values - self.mu) / self.sd
    m = self.model
    logp = np.column_stack([multivariate_normal(m.means_[k], m.covars_[k], allow_singular=True).logpdf(z)
                for k in range(HMM_STATES)])
    a = np.full(HMM_STATES, 1 / HMM_STATES)
    for row in logp:
      a = (a @ m.transmat_) * np.exp(row - row.max())
      a = a / a.sum() if a.sum() > 0 else np.full(HMM_STATES, 1 / HMM_STATES)
    return a[self.order]

# ---- H  RETURN FORECASTS
# Purged, embargoed walk-forward ensemble: LightGBM (Huber) x 3 seeds plus a Ridge anchor.
PARAMS = dict(n_estimators=250, learning_rate=0.03, num_leaves=15, max_depth=5, min_child_samples=150, subsample=0.7,
       subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0, reg_alpha=0.5, objective="huber", alpha=1.5, verbose=-1, n_jobs=1)

class AlphaModel:
  def __init__(self):
    self.trees, self.ridge = [], None
    self.history, self.ic = {}, []  # past predictions and their realised rank IC

  @property
  def ready(self):
    return bool(self.trees)

  def fit(self, panel, target):
    """panel: one row per (date, ticker). target: date x ticker table of vol-scaled forward returns."""
    y = target.stack().rename("y")
    y.index.names = ["date", "ticker"]
    d = panel.join(y).dropna(subset=["y", "mom_252", "vol_63"])
    days = d.index.get_level_values(0)
    uniq = days.unique().sort_values()
    if len(uniq) < MIN_TRAIN_DAYS:
      return False
    pos = pd.Series(np.arange(len(uniq)), uniq).reindex(days).values
    keep = pos <= len(uniq) - 1 - EMBARGO  # labels already ended HORIZON days ago; add the embargo
    d, pos = d[keep], pos[keep]
    self.cols = [c for c in panel.columns]
    x, y = d[self.cols], d["y"].clip(*d["y"].quantile([0.01, 0.99]))
    w = 0.5 ** ((pos.max() - pos) / DECAY_HALFLIFE)
    self.med = x.median().fillna(0.0)
    self.trees = [lgb.LGBMRegressor(random_state=s, **PARAMS).fit(x, y, sample_weight=w) for s in SEEDS]
    self.scale = StandardScaler().fit(x.fillna(self.med))
    self.ridge = Ridge(alpha=50.0).fit(self.scale.transform(x.fillna(self.med)), y, sample_weight=w)
    return True

  def predict(self, rows):
    x = rows[self.cols]
    tree = np.mean([m.predict(x) for m in self.trees], axis=0)
    line = self.ridge.predict(self.scale.transform(x.fillna(self.med)))
    p = pd.Series((1 - RIDGE_BLEND) * tree + RIDGE_BLEND * line, rows.index.get_level_values("ticker")).reindex(RISKY)
    self.history[rows.index.get_level_values(0)[0]] = p
    return ((p - p.mean()) / (p.std() + 1e-12)).clip(-3, 3)

  def update_ic(self, close):
    """Score old forecasts once their five-day outcome is known. Returns the mean of the last 26 forecasts (about one year at default cadence)."""
    for day in sorted(self.history):
      i = close.index.searchsorted(day)
      if i >= len(close) or close.index[i] != day:
        self.history.pop(day)
        continue
      if i + HORIZON >= len(close):
        break
      real = np.log(close.iloc[i + HORIZON] / close.iloc[i])[RISKY]
      self.ic.append(self.history.pop(day).rank().corr(real.rank()))
    recent = [v for v in self.ic[-26:] if np.isfinite(v)]
    return float(np.mean(recent)) if len(recent) >= 6 else 0.0

# ---- I  INVESTMENT COMMITTEE (fixed rules, no language model)
# The investment committee as deterministic rules.
#
# The notebook lets Claude agents fill these roles and ships this exact rule-based stand-in for runs without
# an API key. A backtest must not call a language model that already knows the history, so the rules are used.

def _clean(tilts, risk, conf):
  return ({c: float(np.clip(tilts.get(c, 0), -1, 1)) for c in CLASSES}, float(np.clip(risk, .5, 1.25)), float(np.clip(conf, 0, 1)))

def decide(ret_12m, ml_score, ic, macro, probs):
  """All arguments are known at the close. Returns class tilts, risk multiplier, equity cap, confidence."""
  nz = lambda v: 0.0 if v is None or not np.isfinite(v) else float(v)
  stress = float(np.clip(nz(probs[-1]), 0, 1))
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

# ---- J  RISK AND PORTFOLIO CONSTRUCTION
# Covariance, Black-Litterman fusion and the daily convex allocation problem.
N = len(TICKERS)

def covariance(rets):
  """Half Ledoit-Wolf over a year, half RiskMetrics EWMA, repaired to be positive definite. Daily units."""
  x = rets.tail(COV_LOOKBACK).fillna(0).values
  w = EWMA_LAMBDA ** np.arange(len(x))[::-1]
  ew = (x * (w / w.sum())[:, None]).T @ x
  s = COV_BLEND * LedoitWolf().fit(x).covariance_ + (1 - COV_BLEND) * ew
  val, vec = np.linalg.eigh((s + s.T) / 2)
  val = np.clip(val, 1e-10, None)
  return (vec * val) @ vec.T, np.sqrt(val)[:, None] * vec.T

def expected_returns(s, score, ic, desk):
  """Equilibrium prior + machine-learning views + committee views (all daily)."""
  pi, sd = BL_DELTA * s @ REF, np.sqrt(np.diag(s))
  P, Q, Om = [], [], []
  if score is not None:
    conf = float(np.clip(ic / 0.08, 0.05, 0.80))  # trust is earned by realised skill
    for t in RISKY:
      i = TICKERS.index(t)
      row = np.zeros(N); row[i] = 1
      P.append(row); Q.append(pi[i] + max(ic, .01) * sd[i] * np.sqrt(HORIZON) * score[t] / HORIZON)
      Om.append(BL_TAU * s[i, i] * (1 - conf) / conf)
  conf = float(np.clip(0.6 * desk["confidence"], 0.05, 0.60))
  for c in CLASSES:
    tilt = desk["tilts"][c]
    if abs(tilt) < 0.05:
      continue
    ix = [i for i, t in enumerate(TICKERS) if UNIVERSE[t] == c]
    row = np.zeros(N); row[ix] = 1 / len(ix)
    var = row @ s @ row
    P.append(row); Q.append(row @ pi + AGENT_VIEW_IC * np.sqrt(var) * np.sqrt(HORIZON) / HORIZON * tilt)
    Om.append(BL_TAU * var * (1 - conf) / conf)
  if not P:
    return pi
  P, Q = np.array(P), np.array(Q)
  ts = BL_TAU * s
  return pi + ts @ P.T @ np.linalg.solve(P @ ts @ P.T + np.diag(Om), Q - P @ pi)

class Allocator:
  """max  mu'w - gamma/2 w'Sw - kappa|w - held|   s.t. fully invested, caps, equity cap, volatility budget."""

  def __init__(self):
    kappa = TC_BPS / 1e4 * TURNOVER_AVERSION / HORIZON * 252
    self.w = cp.Variable(N)
    self.mu, self.held = cp.Parameter(N), cp.Parameter(N)
    self.risk, self.vol = cp.Parameter((N, N)), cp.Parameter((N, N))
    self.cap, self.target = cp.Parameter(nonneg=True), cp.Parameter(nonneg=True)
    ub = np.array([1.0 if t == CASH else MAX_WEIGHT for t in TICKERS])
    goal = self.mu @ self.w - cp.sum_squares(self.risk @ self.w) - kappa * cp.norm1(self.w - self.held)
    rules = [cp.sum(self.w) == 1, self.w >= 0, self.w <= ub, EQ @ self.w <= self.cap, cp.norm(self.vol @ self.w, 2) <= self.target]
    self.problem = cp.Problem(cp.Maximize(goal), rules)

  def solve(self, mu, half, held, probs, desk, drawdown):
    self.solved = False
    gamma = BL_DELTA * (1 + REGIME_GAMMA_MULT * probs[-1])
    if not (np.isfinite(mu).all() and np.isfinite(half).all()):
      return held
    scale = float(np.dot(probs, REGIME_VOL_SCALE)) * desk["risk"]
    if drawdown < DD_SOFT:  # drawdown brake
      scale *= 1 - min(1.0, (DD_SOFT - drawdown) / (DD_SOFT - DD_HARD)) * (1 - DD_FLOOR)
    self.mu.value, self.held.value = mu * 252, held
    self.risk.value, self.vol.value = np.sqrt(gamma / 2 * 252) * half, np.sqrt(252) * half
    self.cap.value = min(MAX_EQUITY, desk["cap"])
    self.target.value = max(TARGET_VOL * float(np.clip(scale, *RISK_SCALE_BOUNDS)), 0.01)
    for solver in ("CLARABEL", "ECOS", "SCS"):
      try:
        self.problem.solve(solver=solver)
      except Exception:
        continue
      if self.problem.status in ("optimal", "optimal_inaccurate") and self.w.value is not None:
        self.solved = True
        w = np.clip(self.w.value, 0, None)
        return w / w.sum()
    return held

# ---- K  EXECUTION

def daily_history(algo, symbols, start, fields):
  """{field: table of days x sid} of finished daily bars from start until now."""
  df, out = algo.history(symbols, start, algo.time, Resolution.DAILY), {f: pd.DataFrame() for f in fields}
  for f in fields:
    if df is not None and len(df) and f in df.columns:
      wide = df[f].unstack(level=0)
      wide.columns = [str(c.id) if hasattr(c, "id") else str(c) for c in wide.columns]
      wide.index = pd.DatetimeIndex(wide.index).normalize()
      out[f] = wide.groupby(level=0).last().sort_index()
  return out

class PriceStore:
  """Local table of finished daily bars: loaded once, then only new days are appended."""

  def __init__(self, algo, named, start, fields=("close",)):
    self.algo, self.named, self.start, self.fields = algo, dict(named), start, tuple(fields)
    self.data = {f: pd.DataFrame() for f in self.fields}

  def _fetch(self, names, start):
    key = {str(self.named[n].id): n for n in names}
    raw = daily_history(self.algo, [self.named[n] for n in names], start, self.fields)
    return {f: d.rename(columns=key) for f, d in raw.items()}

  def drop(self, names):
    for n in names:
      self.named.pop(n, None)
    for f in self.fields:
      self.data[f] = self.data[f].drop(columns=[n for n in names if n in self.data[f].columns])

  def update(self):
    names, base = list(self.named), self.data[self.fields[0]]
    if base.empty:
      self.data = self._fetch(names, self.start)
      return
    last = base.index[-1]
    got = self._fetch(names, last - timedelta(days=6))
    ref = got[self.fields[0]]
    if last in ref.index and ((base.loc[last] / ref.loc[last] - 1).abs() > 0.0005).any():  # prices were re-based: reload
      self.data = self._fetch(names, max(self.start, base.index[0] - timedelta(days=7)))
      return
    for f in self.fields:
      fresh = got[f][got[f].index > last]
      if len(fresh):
        self.data[f] = pd.concat([self.data[f], fresh])

  def frame(self, field="close"):
    return self.data[field].ffill(limit=5)

  def trim(self, rows):
    self.data = {f: d.iloc[-rows:] for f, d in self.data.items()}

class Executor:
  """Turns weights into Market-On-Open orders and keeps the backtest inside its order budget."""

  def __init__(self, algo, report):
    self.algo, self.report, self.stopped, self.tickets = algo, report, False, []

  @property
  def halted(self):
    return self._over_budget(0)

  def _over_budget(self, planned):
    """Close the WHOLE book once when the budget is used up, so that no hedge is left alone."""
    algo = self.algo
    if not self.stopped and not algo.live_mode and algo.transactions.orders_count + planned >= MAX_ORDERS:
      self.stopped = True
      self.report.halt("ORDER BUDGET EXHAUSTED: book closed, trading stopped. Shorten the backtest window.")
      algo.liquidate(tag="order budget")
    return self.stopped

  def send(self, symbol, quantity, tag=""):
    quantity = int(quantity)
    if quantity == 0 or self.stopped:
      return None
    today, waiting = self.algo.time.date(), []
    for day, t in self.tickets:  # an old unfilled order must not add to a new one
      if t.status not in (OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.INVALID):
        if day < today:
          t.cancel("not filled at the open")
          self.report.count("stale orders canceled")
        else:
          waiting.append((day, t))
    ticket = self.algo.market_on_open_order(symbol, quantity, tag=tag)
    self.tickets = waiting + [(today, ticket)]
    return ticket

  def rebalance(self, targets, tag=""):
    """targets: {Symbol: weight}. Trades below MIN_TRADE of equity are skipped, unless they close one."""
    if self.halted:
      return
    algo, trades = self.algo, []
    equity = float(algo.portfolio.total_portfolio_value)
    for symbol, w in targets.items():
      price = float(algo.securities[symbol].price)
      if price <= 0 or not np.isfinite(w):
        self.report.count("targets skipped (no price or weight)")
        continue
      held = float(algo.portfolio[symbol].quantity)
      want = int(w * equity / price)
      move = want - held
      if move != 0 and (abs(move) * price >= MIN_TRADE * equity or want == 0):
        trades.append((move * price, symbol, move))
    if not self._over_budget(len(trades)):
      for _, symbol, move in sorted(trades, key=lambda t: t[0]):  # sales first, then purchases
        self.send(symbol, move, tag)

# ---- L  DIAGNOSTICS

class LabReport:
  """Says which file is running, on which dates, and how the run ended. Routine notes stop early, so the heartbeats
  and the final report always fit in the 10 KB of logs that a free account keeps."""

  def __init__(self, algo):
    self.algo, self.used, self.skipped, self.rejected, self.counts = algo, 0, 0, 0, {}
    self.year = self.first = self.last = self.halted = self.start = None
    algo.debug(f"{LAB['id']} {LAB['version']}: algorithm class loaded")

  def say(self, text, reserve=0):
    size = len(text) + 21  # LEAN adds a time stamp
    if self.used + size > LOG_LIMIT - reserve:
      self.skipped += 1
    else:
      self.used += size
      self.algo.log(text)

  def note(self, text):
    self.say(text, 3600)

  def count(self, name, k=1):
    self.counts[name] = self.counts.get(name, 0) + k

  def halt(self, text):
    self.halted = self.algo.time
    self.say(f"{self.halted.date()} {text}")

  def ready(self, symbol, versions):
    self.say(" | ".join(f"{k.upper()} {v}" for k, v in LAB.items()))
    self.say(f"REQUESTED {BACKTEST_START} to {BACKTEST_END} | CAPITAL {INITIAL_CAPITAL:,} | ORDER BUDGET {MAX_ORDERS}")
    self.say("DEPENDENCIES OK: " + ", ".join(versions))
    self.algo.schedule.on(self.algo.date_rules.every_day(symbol), self.algo.time_rules.at(7, 0), self.heartbeat)
    self.say("INITIALIZATION COMPLETE")

  def heartbeat(self):
    a, value = self.algo, float(self.algo.portfolio.total_portfolio_value)
    if self.start is None:
      self.start = a.time
      ok = 0 <= (a.time - datetime(*BACKTEST_START)).days <= 7 and abs(value / INITIAL_CAPITAL - 1) < 0.01
      self.say(f"FIRST SESSION {a.time.date()} | capital {value:,.0f} | {'as requested' if ok else 'NOT AS REQUESTED'}")
    if a.time.year != self.year:
      self.year, held = a.time.year, sum(1 for h in a.portfolio.values() if h.invested)
      self.say(f"HEARTBEAT {a.time.date()} | value {value:,.0f} | orders {a.transactions.orders_count} | positions {held}"
           + (" | HALTED" if self.halted else ""))

  def on_order(self, event):
    if event.status == OrderStatus.FILLED:
      self.last = self.algo.time
      self.first = self.first or self.last
    elif event.status == OrderStatus.INVALID:
      self.rejected += 1
      if self.rejected <= 3:
        self.say(f"ORDER REJECTED {event.symbol.value}: {str(event.message)[:120]}")

  def finish(self, *lines):
    a, end = self.algo, datetime(*BACKTEST_END)
    status = ("ENDED EARLY" if (end - a.time).days > 5 else "ORDER BUDGET EXHAUSTED" if self.halted
         else "NO TRADES: check data and counts" if self.last is None
         else "STOPPED TRADING LONG BEFORE THE END" if (a.time - self.last).days > 400 else "COMPLETED")
    day = lambda t: t.date() if t else "none"
    self.say(f"FINAL STATUS: {status}")
    self.say(f"FINAL DATE {a.time.date()} | requested {end.date()} | trades from {day(self.first)} to {day(self.last)} | halted {day(self.halted)}")
    self.say(f"ORDERS {a.transactions.orders_count} of {MAX_ORDERS} | rejected {self.rejected} | "
         + " | ".join(f"{k} {v}" for k, v in self.counts.items()))
    for text in lines:
      self.say(text)
    self.say(f"FINAL PORTFOLIO VALUE {float(a.portfolio.total_portfolio_value):,.2f} | notes left out {self.skipped}")
