# ==============================================================================
# ALGO TRADING LABS
# Laboratory 02: Regime-aware, meta-labeled trend
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: Regime_Aware_Meta_Labeled_Technical_Ensemble_Claude.ipynb
# Strategy: seven trend indicators vote on SPY; a stacked model sizes the bet; a turbulent regime cuts it
# Data: SPY daily bars
# Libraries: listed in section F
# Approximation: signal at the close, trade at the next open
# Approximation: the Claude overlay (an audit layer) is not included
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class

# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab02MetaLabeledTrend(QCAlgorithm):

  def initialize(self):
    self.report = LabReport(self)  # the first message says which file is running
    versions = _load_scientific_libraries()
    self.set_start_date(*BACKTEST_START)
    self.set_end_date(*BACKTEST_END)
    self.set_cash(INITIAL_CAPITAL)
    self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
    self.settings.seed_initial_prices = True
    self.use_meta = self.get_parameter("use_meta", USE_META) == 1
    self.allow_short = self.get_parameter("allow_short", ALLOW_SHORT) == 1
    self.threshold = self.get_parameter("prob_threshold", PROB_THRESHOLD)

    self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
    self.set_benchmark(self.spy)
    self.store = PriceStore(self, {"SPY": self.spy}, datetime(*HISTORY_START), FIELDS)
    self.executor = Executor(self, self.report)
    self.model, self.fit_year, self.raw = MetaModel(), None, {}

    self.train(self.date_rules.month_start(self.spy), self.time_rules.at(6, 0), self.refit)
    self.schedule.on(self.date_rules.every_day(self.spy), self.time_rules.at(8, 0), self.trade)
    self.report.ready(self.spy, versions)

  def bars(self):
    self.store.update()
    self.store.trim(TRAIN_YEARS * 252 + WARMUP_ROWS)
    d = pd.DataFrame({f: self.store.data[f]["SPY"] for f in FIELDS}).dropna(subset=["close"])
    d["high"] = d[["open", "high", "low", "close"]].max(axis=1)
    d["low"] = d[["open", "high", "low", "close"]].min(axis=1)
    d["volume"] = d["volume"].where(d["volume"] > 0).ffill().fillna(1.0)
    return d

  def refit(self):
    """Once a year, on finished trades only (rolling window, at least five years)."""
    if self.fit_year == self.time.year:
      return
    d = self.bars()
    f = build_features(d)
    if len(f.dropna()) < MIN_TRAIN_DAYS:
      return
    if not self.model.fit(d, f):  # keep the previous model and try again next month
      self.report.count("model fits failed")
      return
    self.report.count("model fits")
    self.fit_year = self.time.year
    self.report.note(f"meta-model refit on {self.model.n} finished trades")

  def trade(self):
    if self.executor.halted:
      return
    d = self.bars().tail(SIGNAL_ROWS)
    if len(d) < 600:
      return
    f = build_features(d)
    vol = float(np.log(d["close"]).diff().ewm(span=20).std().iloc[-1] * np.sqrt(252))
    if not vol > 0:
      return
    if self.use_meta:
      got = self.model.score(f) if self.model.ready else None
      if got is None:
        self.report.count("days without a forecast")
        return
      side, p, reg = got
      size = bet_size(p) if p > self.threshold else 0.0
      size = round(size / SIZE_STEP) * SIZE_STEP
      raw = side * size * TARGET_VOL / vol * (1 - TURBULENCE_CUT * reg[-1])
      self.plot("Meta-label", "P(success)", p)
      self.plot("Regime", "P(turbulent)", float(reg[-1]))
    else:
      raw = float(np.sign(trend_vote(f).iloc[-1])) * TARGET_VOL / vol
    if not self.allow_short:
      raw = max(raw, 0.0)

    # Strategy-level volatility target, measured on the raw signal's own past returns
    r = d["close"].pct_change()
    past = pd.Series({t: w * r.loc[n] for (t, w), n in zip(self.raw.items(), list(self.raw)[1:] + [d.index[-1]]) if n in r.index}, dtype=float)
    self.raw[d.index[-1]] = raw
    if len(self.raw) > 400:
      self.raw.pop(next(iter(self.raw)))
    realised = float(past.ewm(span=63, min_periods=21).std().iloc[-1] * np.sqrt(252)) if len(past) >= 21 else np.nan
    scale = min(TARGET_VOL / realised, 10.0) if realised and np.isfinite(realised) else 1.0
    w = float(np.clip(raw * scale, -MAX_LEVERAGE, MAX_LEVERAGE))
    self.executor.rebalance({self.spy: 0.99 * w}, "meta trend")
    self.plot("Exposure", "SPY weight", w)

  def on_order_event(self, event):
    self.report.on_order(event)

  def on_end_of_algorithm(self):
    self.report.finish()

# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 02",
    "name": "Regime-aware, meta-labeled trend",
    "version": "V2.0",
    "trading": "daily decision, trades above 1% of equity",
    "training": "once a year",
    "window": "rolling 10 years",
    "universe": "SPY",
    "data": "SPY daily bars"}
BACKTEST_START = (2010, 1, 4)
BACKTEST_END = (2025, 12, 31)
INITIAL_CAPITAL = 1_000_000
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
MIN_TRADE = 0.01  # smallest trade, as a share of equity
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
USE_META = 1  # 0 = trade the plain seven-indicator vote
ALLOW_SHORT = 1
PROB_THRESHOLD = 0.50
# Fixed settings
TRAIN_YEARS = 10  # rolling window (V1 used all data since 2003)
MIN_TRAIN_DAYS = 1260
WARMUP_ROWS = 700  # extra days for slow indicators
SIGNAL_ROWS = 1100  # lets a 200-day EMA settle
HISTORY_START = (2003, 1, 1)
TARGET_VOL, MAX_LEVERAGE = 0.15, 1.5
TURBULENCE_CUT, SIZE_STEP = 0.50, 0.10

# ---- E  TABLES USED BY THE ALGORITHM CLASS
FIELDS = ("open", "high", "low", "close", "volume")

# ---- F  DEFERRED SCIENTIFIC LIBRARIES

def _load_scientific_libraries():
  """Import inside initialize() and name the library that fails. Returns the versions for the log."""
  global np, pd, multivariate_normal, GaussianHMM, lgb, norm, ExtraTreesClassifier, LogisticRegression, make_pipeline, StandardScaler, sliding_window_view
  step = ""
  try:
    step = "NumPy"
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view
    step = "Pandas"
    import pandas as pd
    step = "SciPy"
    from scipy.stats import multivariate_normal
    from scipy.stats import norm
    step = "hmmlearn"
    from hmmlearn.hmm import GaussianHMM
    step = "LightGBM"
    import lightgbm as lgb
    step = "scikit-learn"
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
  except Exception as exc:
    raise RuntimeError(f"{step} dependency failed: {exc}") from exc
  import importlib
  return [f"{m} {importlib.import_module(m).__version__}" for m in ("numpy", "pandas", "scipy", "hmmlearn", "lightgbm", "sklearn")]

# ---- H  REGIME MODEL
# Gaussian HMM on trend, volatility and efficiency. States: 0 calm, 1 normal, 2 turbulent. Forward filter only.
COLS = ["ret_21", "vol_yz_20", "eff_ratio"]

class FilteredRegimeModel:
  def __init__(self, n=3, seed=42, restarts=3):
    self.n, self.seed, self.restarts = n, seed, restarts

  @staticmethod
  def frame(f):
    x = f[COLS].copy()
    x["vol_yz_20"] = np.log(x["vol_yz_20"])
    return x.replace([np.inf, -np.inf], np.nan).dropna()

  def fit(self, x):
    self.mu, self.sd = x.mean(), x.std().replace(0, 1.0)
    z, best = ((x - self.mu) / self.sd).values, None
    for r in range(self.restarts):
      m = GaussianHMM(self.n, covariance_type="full", n_iter=300, tol=1e-4, random_state=self.seed + r)
      try:
        m.fit(z)
        s = m.score(z)
      except Exception:
        continue
      if np.isfinite(s) and (best is None or s > best[0]):
        best = (s, m)
    if best is None:
      return None
    m = best[1]
    o = np.argsort(m.means_[:, COLS.index("vol_yz_20")])
    self.means, self.covs = m.means_[o], m.covars_[o] + 1e-6 * np.eye(z.shape[1])
    self.start = np.clip(m.startprob_[o], 1e-6, None); self.start /= self.start.sum()
    self.trans = m.transmat_[np.ix_(o, o)] + 1e-9
    self.trans /= self.trans.sum(1, keepdims=True)
    return self

  def filter(self, x):
    z = ((x - self.mu) / self.sd).values
    ll = np.column_stack([multivariate_normal(self.means[k], self.covs[k], allow_singular=True).logpdf(z) for k in range(self.n)])
    lik = np.exp(ll - ll.max(axis=1, keepdims=True))
    a, out = self.start, np.empty_like(lik)
    for t in range(len(z)):
      p = (a if t == 0 else a @ self.trans) * lik[t]
      a = p / p.sum() if p.sum() > 0 else a
      out[t] = a
    return pd.DataFrame(out, x.index, [f"regime_p{k}" for k in range(self.n)])

# ---- H  META-LABELING MODEL
# Triple-barrier labels, sample uniqueness and the stacked secondary model that sizes the bet.
SEED, MAX_HOLD, VOL_SPAN = 42, 10, 50

def triple_barrier(data, side):
  """Did the trend vote's trade hit +1 horizon-volatility before -1 (or finish positive after 10 days)?"""
  c, h, l = (data[k].values for k in ("close", "high", "low"))
  hv = (np.log(data["close"]).diff().ewm(span=VOL_SPAN).std() * np.sqrt(MAX_HOLD)).values
  pos, rows = data.index.get_indexer(side.index), []
  for p, s in zip(pos, side.values):
    end = p + MAX_HOLD
    if s == 0 or hv[p] != hv[p] or end >= len(c):
      continue
    up, dn, res = c[p] * (1 + hv[p]), c[p] * (1 - hv[p]), None
    for j in range(p + 1, end + 1):
      a, b = h[j] >= up, l[j] <= dn
      if a and b: res = (j, 0); break  # both in one bar: assume the stop came first
      if a: res = (j, int(s > 0)); break
      if b: res = (j, int(s < 0)); break
    rows.append((data.index[p], p, *(res or (end, int((c[end] / c[p] - 1) * s > 0)))))
  ev = pd.DataFrame(rows, columns=["date", "start", "stop", "label"]).set_index("date")
  # overlapping trades share information: weight each by its average uniqueness
  load = np.zeros(len(c) + 2)
  np.add.at(load, ev["start"].values + 1, 1); np.add.at(load, ev["stop"].values + 1, -1)
  inv = 1.0 / np.maximum(np.cumsum(load), 1)
  cum = np.r_[0, np.cumsum(inv)]
  u = (cum[ev["stop"].values + 1] - cum[ev["start"].values + 1]) / (ev["stop"] - ev["start"]).values
  ev["weight"] = u / u.mean()
  return ev

def _models():
  return {"gbm": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=60, subsample=0.7, subsample_freq=1,
                   colsample_bytree=0.6, reg_lambda=2.0, random_state=SEED, verbose=-1, n_jobs=1),
      "trees": ExtraTreesClassifier(300, max_depth=6, min_samples_leaf=60, max_features=0.3, n_jobs=1, random_state=SEED),
      "logit": make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))}

def _fit(name, m, x, y, w):
  return m.fit(x, y, logisticregression__sample_weight=w) if name == "logit" else m.fit(x, y, sample_weight=w)

def _logit(p):
  p = np.clip(p, 1e-4, 1 - 1e-4)
  return np.log(p / (1 - p))

def design(f, regime):
  vote = trend_vote(f)
  x = f.join(regime)
  return x.assign(side=np.sign(vote), vote_strength=vote.abs() / 7)

class MetaModel:
  """Fitted only on trades that were finished before the refit date."""
  ready = False

  def fit(self, data, f):
    f = f.dropna()
    side = np.sign(trend_vote(f))
    ev = triple_barrier(data, side)
    obs = FilteredRegimeModel.frame(f)
    regime = FilteredRegimeModel().fit(obs)
    if regime is None:  # the regime model did not converge
      return False
    x = design(f, regime.filter(obs)).loc[ev.index].dropna()
    ev = ev.loc[x.index]
    y, w = ev["label"].values, ev["weight"].values
    cut = int(len(x) * 0.8)
    inner = np.flatnonzero(ev["stop"].values[:cut] < ev["start"].values[cut])  # purge trades that overlap the slice
    val = {k: _fit(k, m, x.iloc[inner], y[inner], w[inner]).predict_proba(x.iloc[cut:])[:, 1] for k, m in _models().items()}
    z = np.column_stack([_logit(v) for v in val.values()])
    self.stack = LogisticRegression(C=1.0).fit(z, y[cut:], sample_weight=w[cut:]) if len(set(y[cut:])) == 2 else None
    self.models = {k: _fit(k, m, x, y, w) for k, m in _models().items()}
    self.regime, self.cols, self.ready, self.n = regime, list(x.columns), True, len(x)
    return True

  def score(self, f):
    """Side, probability of success and regime probabilities for the last row of f."""
    obs = FilteredRegimeModel.frame(f)
    reg = self.regime.filter(obs)
    x = design(f, reg)[self.cols].iloc[[-1]]
    if x.isna().any(axis=1).iloc[0]:
      return None
    z = np.column_stack([_logit(m.predict_proba(x)[:, 1]) for m in self.models.values()])
    p = self.stack.predict_proba(z)[0, 1] if self.stack is not None else 1 / (1 + np.exp(-z.mean()))
    return float(x["side"].iloc[0]), float(p), reg.iloc[-1].values

def bet_size(p):
  """Map a probability of success to a size between 0 and 1 (Lopez de Prado, 2018, ch. 10)."""
  p = float(np.clip(p, 1e-6, 1 - 1e-6))
  return max(0.0, 2 * norm.cdf((p - 0.5) / np.sqrt(p * (1 - p))) - 1)

# ---- G  INDICATORS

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
  """View of every complete window, and a helper that puts results back on the index."""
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
  """Cloud as seen today; the Chikou line is left out because it looks ahead."""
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

# ---- G  FEATURES AND TREND VOTE
# Eighty-odd stationary features from open, high, low, close and volume, plus the seven-indicator trend vote.

def build_features(data):
  o, h, l, c, v = (data[k] for k in ("open", "high", "low", "close", "volume"))
  lp = np.log(c)
  lr = lp.diff()
  f = {}
  for n in (1, 5, 10, 21, 63, 126, 252):
    f[f"ret_{n}"] = lp - lp.shift(n)
  vol20 = lr.rolling(20).std()
  for n in (5, 21, 63):
    f[f"mom_z_{n}"] = f[f"ret_{n}"] / (vol20 * np.sqrt(n))
  f["ret_252_ex21"] = f["ret_252"] - f["ret_21"]
  # trend
  a14 = atr(h, l, c, 14)
  for n in (10, 20, 50, 100, 200):
    f[f"dist_ema_{n}"] = (c - ema(c, n)) / a14
  f["ema_10_50"] = ema(c, 10) / ema(c, 50) - 1
  f["ema_50_200"] = ema(c, 50) / ema(c, 200) - 1
  line, _, hist = macd(c)
  f["macd_n"], f["macd_hist_n"] = line / c, hist / c
  f["macd_hist_slope"] = f["macd_hist_n"].diff(3)
  dx, pdi, mdi = adx(h, l, c)
  f["adx"], f["di_spread"] = dx, pdi - mdi
  up, dn = aroon(h, l)
  f["aroon_osc"] = up - dn
  ten, kij, sa, sb = ichimoku(h, l)
  top, bot = np.maximum(sa, sb), np.minimum(sa, sb)
  f["ichi_tk"] = (ten - kij) / c
  f["ichi_cloud_pos"] = pd.Series(np.where(c > top, (c - top) / c, np.where(c < bot, (c - bot) / c, 0.0)), c.index).where(top.notna())
  f["ichi_cloud_thick"] = (sa - sb) / c
  st_dir, st_line = supertrend(h, l, c)
  f["supertrend_dir"], f["supertrend_dist"] = st_dir, (c - st_line) / c
  k_line, er = kama(c)
  f["kama_dist"], f["eff_ratio"] = c / k_line - 1, er
  for n in (20, 63):
    slope, r2 = rolling_trend_stats(lp, n)
    f[f"lin_slope_{n}"], f[f"lin_r2_{n}"] = slope * 252, r2
  # oscillators
  for n in (2, 14, 28):
    f[f"rsi_{n}"] = rsi(c, n)
  k, d = stochastic(h, l, c)
  f["stoch_k"], f["stoch_kd"] = k, k - d
  f["willr"], f["cci"], f["tsi"], f["mfi"] = williams_r(h, l, c), cci(h, l, c), tsi(c), mfi(h, l, c, v)
  f["rsi_x_adx"] = (f["rsi_14"] - 50) * dx / 100
  # volatility and channels
  f["atr_pct"], f["atr_ratio_5_50"] = a14 / c, atr(h, l, c, 5) / atr(h, l, c, 50)
  bm, bu, bl = bollinger(c)
  _, ku, kl = keltner(h, l, c)
  f["bb_pctb"], f["bb_width"] = (c - bl) / (bu - bl), (bu - bl) / bm
  f["bb_width_z"] = zscore(f["bb_width"], 126)
  f["squeeze"] = ((bu < ku) & (bl > kl)).astype(float)
  for n in (20, 55):
    dh, dl = donchian(h, l, n)
    f[f"donch_pos_{n}"] = (c - dl) / (dh - dl).replace(0, np.nan)
  f["vol_park_20"], f["vol_gk_20"] = parkinson_vol(h, l, 20), garman_klass_vol(o, h, l, c, 20)
  f["vol_yz_20"], f["vol_yz_60"] = yang_zhang_vol(o, h, l, c, 20), yang_zhang_vol(o, h, l, c, 60)
  f["vol_ratio"] = f["vol_yz_20"] / f["vol_yz_60"]
  f["vol_of_vol"] = f["vol_yz_20"].rolling(63).std() / f["vol_yz_20"].rolling(63).mean()
  f["ulcer"], f["drawdown_252"] = ulcer_index(c), c / c.rolling(252).max() - 1
  # distribution shape and memory
  f["skew_63"], f["kurt_63"] = lr.rolling(63).skew(), lr.rolling(63).kurt()
  f["autocorr_63"], f["hurst_100"] = lr.rolling(63).corr(lr.shift(1)), rolling_hurst(lp, 100)
  # volume
  ob = obv(c, v)
  f["obv_slope"] = (ob - ob.shift(21)) / v.rolling(21).sum()
  f["cmf"], f["vol_z"] = cmf(h, l, c, v), zscore(np.log(v), 63)
  f["pv_corr"] = lr.rolling(21).corr(np.log(v).diff())
  tp = (h + l + c) / 3
  f["vwap_dist_20"] = c / ((tp * v).rolling(20).sum() / v.rolling(20).sum()) - 1
  # candles
  rng = (h - l).replace(0, np.nan)
  f["body"] = (c - o) / rng
  f["upper_wick"], f["lower_wick"] = (h - np.maximum(o, c)) / rng, (np.minimum(o, c) - l) / rng
  f["gap"], f["range_z"] = np.log(o / c.shift()), zscore(np.log(h / l), 63)
  f["ffd_z"] = zscore(fracdiff_ffd(lp), 252)
  # weekly indicators, only from weeks that are over
  w = data.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
  wc = w["close"]
  wf = pd.DataFrame({"w_rsi": rsi(wc), "w_macd_hist": macd(wc)[2] / wc, "w_trend": wc / ema(wc, 26) - 1,
            "w_adx": adx(w["high"], w["low"], wc)[0], "w_ret_13": np.log(wc).diff(13)})
  wf = wf[wf.index <= data.index[-1]].reindex(c.index, method="ffill")
  out = pd.concat([pd.DataFrame(f), wf], axis=1)
  return out.replace([np.inf, -np.inf], np.nan)

def trend_vote(f):
  """Primary model: seven classic trend indicators vote; the sign is the side of the trade."""
  cols = ["ema_10_50", "supertrend_dir", "macd_hist_n", "ichi_cloud_pos", "di_spread", "ret_126", "kama_dist"]
  return np.sign(f[cols]).fillna(0).sum(axis=1)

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

  def add(self, named):
    """Load the full look-back of symbols that are not stored yet."""
    self.named.update({n: s for n, s in named.items() if n not in self.named})
    new = [n for n in self.named if n not in self.data[self.fields[0]].columns]
    if new:
      got = self._fetch(new, self.start)
      for f in self.fields:
        self.data[f] = pd.concat([self.data[f], got[f]], axis=1).sort_index()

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
