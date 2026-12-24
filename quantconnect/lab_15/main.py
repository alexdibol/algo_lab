# ==============================================================================
# ALGO TRADING LABS
# Laboratory 15: Autonomous portfolio
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: Lab_15_Autonomous_Quantitative_Portfolio.ipynb
# Strategy: twelve strategies as virtual books, equal risk contribution at 5% volatility, and a risk gate on every allocation
# Data: 23 ETFs, 100 largest S&P 500 members, SPY constituents, VIX index
# Libraries: listed in section F
# Approximation: nine strategies are rebuilt on ETFs; MNA, VIXY, PBP, IWD, IWF and QUAL are fund proxies
# Approximation: the ML forecasts and the Claude committee are not included; the risk gate is a set of fixed rules
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class
from collections import defaultdict


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab15AutonomousPortfolio(QCAlgorithm):

  def initialize(self):
    self.report = LabReport(self)  # the first message says which file is running
    versions = _load_scientific_libraries()
    self.set_start_date(*BACKTEST_START)
    self.set_end_date(*BACKTEST_END)
    self.set_cash(INITIAL_CAPITAL)
    self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
    self.settings.seed_initial_prices = True
    self.universe_settings.resolution = Resolution.DAILY
    self.rule = self.get_parameter("allocation", ALLOCATION)
    self.trade_every = self.get_parameter("trade_every", TRADE_EVERY)
    self.band, self.max_gross_assets, self.count = ALLOCATION_BAND, MAX_GROSS_ASSETS, 0
    self.rate = ShortRate(self)

    # Trade at the prices of the day (VIXY, UNG and USO had reverse splits, which make adjusted prices huge); signals use adjusted history
    self.symbols = {t: self.add_equity(t, Resolution.DAILY, data_normalization_mode=DataNormalizationMode.RAW).symbol for t in ETFS}
    self.spy = self.symbols["SPY"]
    self.set_benchmark(self.spy)
    vix = self.add_index("VIX", Resolution.DAILY).symbol
    start = datetime(*HISTORY_START)
    self.etfs, self.vix = PriceStore(self, self.symbols, start, mode=DataNormalizationMode.ADJUSTED), PriceStore(self, {"VIX": vix}, start)
    self.stocks, self.known, self.members = PriceStore(self, {"SPY": self.spy}, datetime(*STOCK_HISTORY_START), mode=DataNormalizationMode.ADJUSTED), {"SPY": self.spy}, []
    self.big = []
    self.sleeves, self.alloc, self.month, self.peak = StockSleeves(), {}, None, 0.0
    self.executor = Executor(self, self.report)
    self.add_universe(self.universe.etf(self.spy, self.universe_settings, self._members))
    self.schedule.on(self.date_rules.every_day(self.spy), self.time_rules.at(8, 0), self.trade)
    self.report.ready(self.spy, versions)

  def _members(self, constituents):
    ranked = sorted((c for c in constituents if c.weight), key=lambda c: c.weight, reverse=True)
    self.big = [c.symbol for c in ranked[:100]]
    return []

  # --- one decision every morning, on finished closes only
  def trade(self):
    if self.executor.halted:
      return
    if len(self.big) < 40:
      self.report.count("days waiting for index members")
      return
    new_month = self.time.month != self.month
    self.month = self.time.month
    if new_month:
      named = {sid(s): s for s in self.big}
      self.known.update(named)
      keep = set(named) | self.sleeves.held() | {"SPY"}
      self.stocks.drop([n for n in self.stocks.named if n not in keep])
      self.stocks.add(named)
      self.members = list(named)
    self.etfs.update(); self.vix.update(); self.stocks.update()
    self.etfs.trim(ETF_ROWS + 10); self.vix.trim(ETF_ROWS + 300); self.stocks.trim(STOCK_ROWS)

    px = self.etfs.frame()
    px = px[px["SPY"].notna()].iloc[-ETF_ROWS:].reindex(columns=ETFS)
    cash = self.rate.series(px.index) / 252
    weights = build(px, self.vix.frame()["VIX"].reindex(px.index).ffill(), cash)
    today = {k: w.iloc[-1].to_dict() for k, w in weights.items()}
    table = self.stocks.frame()
    today.update(self.sleeves.step(table, [n for n in self.members if n in table.columns], new_month, float(cash.iloc[-1])))

    value = float(self.portfolio.total_portfolio_value)
    self.peak = max(self.peak, value)
    if new_month or not self.alloc:
      R = sleeve_returns(weights, px, cash)
      for k in NAMES:
        R[k] = pd.Series(self.sleeves.returns[k], dtype=float).reindex(R.index)
      E = estimates(R.iloc[-756:], px["SPY"].pct_change() - cash)
      self.report.count("allocations" if E is not None else "allocations impossible (too little history)")
      if E is None:
        return
      w, hit = risk_gate(allocate(E, self.rule), E, 1 - value / self.peak)
      new = dict(zip(E["el"], w))
      moved = sum(abs(new.get(k, 0) - self.alloc.get(k, 0)) for k in set(new) | set(self.alloc))
      if moved > self.band * max(sum(self.alloc.values()), 1e-9) or set(new) != set(self.alloc):
        self.alloc = new
      if self.time.month == 1:
        self.report.note(" | ".join(f"{k} {x:.2f}" for k, x in sorted(self.alloc.items(), key=lambda t: -t[1])) + f" | limits {hit}")
      for k, x in list(self.alloc.items())[:9]:  # free accounts can plot ten series
        self.plot("Allocation", k, x)

    self.count += 1
    if not new_month and self.count % self.trade_every:  # the virtual books above are still updated every day
      return
    # net the twelve books into one order list: offsetting positions never reach the market
    target = defaultdict(float)
    for k, a in self.alloc.items():
      for n, x in today.get(k, {}).items():
        target[n] += a * x
    gross = sum(abs(x) for x in target.values())
    scale = min(1.0, self.max_gross_assets / gross) if gross > 0 else 0.0
    orders = {}
    for n, x in target.items():
      symbol = self.symbols.get(n) or self.known.get(n)
      if symbol is None:
        continue
      if not self.securities.contains_key(symbol):
        self.add_security(symbol, Resolution.DAILY)
      orders[symbol] = scale * x
    self.executor.rebalance(orders, "portfolio")
    if new_month:
      self.plot("Risk", "Gross exposure", scale * gross)
      self.plot("Risk", "Drawdown %", 100 * (1 - value / self.peak))

  def on_order_event(self, event):
    self.report.on_order(event)

  def on_end_of_algorithm(self):
    self.report.finish()


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 15",
    "name": "Autonomous portfolio",
    "version": "V2.0",
    "trading": "every 10 sessions and at month start",
    "training": "covariance and allocation monthly",
    "window": "rolling 504 days (covariance), 1,000 (signals)",
    "universe": "23 ETFs + 100 largest S&P 500 members",
    "data": "ETF and stock daily bars, VIX, policy rate"}
BACKTEST_START = (2017, 1, 3)  # nine years fit the order budget
BACKTEST_END = (2025, 12, 31)
INITIAL_CAPITAL = 5_000_000
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
MIN_TRADE = 0.0075  # smallest trade, as a share of equity
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
ALLOCATION = "erc"  # erc (declared in advance) | trend_tilt | equal
TRADE_EVERY = 10  # sessions between order rounds (1 = daily); saves orders
# Fixed settings
HISTORY_START, STOCK_HISTORY_START = (2009, 6, 1), (2015, 9, 1)
ETF_ROWS, STOCK_ROWS = 1000, 300
ALLOCATION_BAND, MAX_GROSS_ASSETS = 0.10, 1.85


# ---- F  DEFERRED SCIENTIFIC LIBRARIES


def _load_scientific_libraries():
  """Import inside initialize() and name the library that fails. Returns the versions for the log."""
  global np, pd, LedoitWolf
  step = ""
  try:
    step = "NumPy"
    import numpy as np
    step = "Pandas"
    import pandas as pd
    step = "scikit-learn"
    from sklearn.covariance import LedoitWolf
  except Exception as exc:
    raise RuntimeError(f"{step} dependency failed: {exc}") from exc
  import importlib
  return [f"{m} {importlib.import_module(m).__version__}" for m in ("numpy", "pandas", "sklearn")]


# ---- G  NINE STRATEGIES ON ETFS
# Nine strategies rebuilt on liquid ETFs. Each returns a table of notional weights (rows = days, columns = tickers).
#
# A row uses closes up to and including its own day; the portfolio trades it at the next open.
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
  st = 7.5 / 1.9 * ex["SHY"] - ex["IEF"]  # return of the steepener per unit of IEF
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
  for k, w in W.items():  # no weight before the fund itself trades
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


# ---- G  THREE STRATEGIES ON STOCKS
# Three strategies on the 100 largest S&P 500 members: pairs, news drift and equity factors.
#
# They run as virtual books from the first day. Their own returns decide later how much capital they receive.
NAMES = ["Pairs trading", "News drift", "Equity factors"]


class StockSleeves:
  def __init__(self, n_pairs=10, n_side=15):
    self.n_pairs, self.n_side = n_pairs, n_side
    self.pairs, self.pair_age, self.events, self.factor = [], 10 ** 6, [], {}
    self.past = []  # weights of the last two days
    self.returns = {k: {} for k in NAMES}

  # --- Lab 4: distance pairs, one year to form, six months to trade
  def _form_pairs(self, px, members):
    f = px[members].iloc[-253:].dropna(axis=1)
    self.pairs, self.pair_age = [], 0
    if f.shape[1] < 20 or len(f) < 253:
      return
    x = (f / f.iloc[0]).values
    q = (x ** 2).sum(0)
    d = q[:, None] + q[None] - 2 * x.T @ x
    d[np.tril_indices(len(q))] = np.inf
    used = set()
    for k in np.argsort(d, axis=None)[:3000]:
      i, j = np.unravel_index(k, d.shape)
      if i in used or j in used:
        continue
      used |= {i, j}
      self.pairs.append(dict(a=f.columns[i], b=f.columns[j], sd=(x[:, i] - x[:, j]).std(), a0=f.iloc[0, i], b0=f.iloc[0, j], pos=0))
      if len(self.pairs) == self.n_pairs:
        break

  def _pairs(self, px, members):
    self.pair_age += 1
    if self.pair_age >= 126:
      self._form_pairs(px, members)
    w, last = {}, px.iloc[-1]
    for p in self.pairs:
      z = (last.get(p["a"], np.nan) / p["a0"] - last.get(p["b"], np.nan) / p["b0"]) / p["sd"]
      if not np.isfinite(z):
        p["pos"] = 0
      elif p["pos"] == 0 and abs(z) > 2:
        p["pos"] = -int(np.sign(z))
      elif p["pos"] != 0 and z * p["pos"] >= 0:
        p["pos"] = 0
      if p["pos"]:
        w[p["a"]] = w.get(p["a"], 0) + p["pos"] / self.n_pairs
        w[p["b"]] = w.get(p["b"], 0) - p["pos"] / self.n_pairs
    return w

  # --- Lab 7: follow shocks above 5% and four standard deviations
  def _news(self, r, members):
    ab = r[members].sub(r[members].mean(axis=1), axis=0)
    z = ab.iloc[-1] / ab.iloc[-61:-1].std()
    hit = z.index[(z.abs() > 4) & (ab.iloc[-1].abs() > .05)]
    self.events = [(n, s, a + 1) for n, s, a in self.events if a + 1 < 20] + [(n, float(np.sign(ab[n].iloc[-1])), 0) for n in hit]
    w = {}
    for n, s, _ in self.events:
      w[n] = float(np.clip(w.get(n, 0) + s, -1, 1))
    k = max(sum(abs(x) for x in w.values()), 10)
    w = {n: x / k for n, x in w.items()}
    if w:
      w["SPY"] = -sum(w.values())  # market hedge
    return w

  # --- Lab 12: momentum, low risk and reversal; beta-scaled legs
  def _factors(self, px, r, members):
    u = [n for n in members if px[n].iloc[-253:].notna().all()]
    if len(u) < 2 * self.n_side:
      return {}
    rank = lambda s: s.rank(pct=True) - .5
    c, y, mkt = px[u], r[u].iloc[-252:], r[members].iloc[-252:].mean(axis=1)
    score = rank(c.iloc[-22] / c.iloc[-253]) - rank(y.std()) - rank(c.iloc[-1] / c.iloc[-22])
    beta = y.apply(lambda s: s.cov(mkt)) / mkt.var()
    o = score.sort_values().index
    lo, hi = o[:self.n_side], o[-self.n_side:]
    w = pd.concat([pd.Series(1 / self.n_side / max(beta[hi].mean(), .4), hi), pd.Series(-1 / self.n_side / max(beta[lo].mean(), .4), lo)])
    return (w / w.abs().sum() * 2).to_dict()

  # --- one call per finished day
  def step(self, px, members, new_month, cash):
    """px: closes of the members plus SPY and every name still held. Returns today's weights of the three sleeves."""
    r = px.iloc[-262:].pct_change(fill_method=None).clip(-.95, 3)
    today = r.iloc[-1]
    if len(self.past) == 2:  # weights of two closes ago earn today's return
      for k in NAMES:
        old, before = self.past[0][k], self.past[1][k]
        pnl = sum(w * (0.0 if not np.isfinite(today.get(n, np.nan)) else today[n] - cash) for n, w in old.items())
        turn = sum(abs(before.get(n, 0) - old.get(n, 0)) for n in set(old) | set(before))
        short = -sum(min(w, 0) for w in old.values())
        self.returns[k][px.index[-1]] = pnl - turn * 10 / 1e4 - short * .005 / 252
    if new_month or not self.factor:
      self.factor = self._factors(px, r, members)
    w = {"Pairs trading": self._pairs(px, members), "News drift": self._news(r, members), "Equity factors": dict(self.factor)}
    self.past = (self.past + [w])[-2:]
    return w

  def held(self):
    return {n for d in self.past for w in d.values() for n in w} | {n for p in self.pairs for n in (p["a"], p["b"])}


# ---- J  ALLOCATION AND RISK GATE
# From twelve return streams to capital: covariance, equal risk contribution and the risk gate.
VOL_TARGET, MAX_GROSS, MAX_RISK_SHARE, MAX_BETA = 0.05, 4.0, 0.25, 0.20
DD_SOFT, DD_HARD, DD_FLOOR = 0.04, 0.10, 0.50
VOL_FLOOR, COV_DAYS, MIN_HIST, HALFLIFE = 0.02, 504, 252, 42


def estimates(R, spx):
  """What may be known today. A strategy needs a year of history and a live return."""
  el = [k for k in R if R[k].notna().sum() >= MIN_HIST and np.isfinite(R[k].iloc[-1]) and R[k].iloc[-MIN_HIST:].std() > 0]
  if len(el) < 3:
    return None
  X = R[el].tail(COV_DAYS).dropna()
  v = X.std().values
  cov = LedoitWolf().fit(X.values / v).covariance_ * np.outer(v, v) * 252  # shrink correlations, not raw covariances
  w = 0.5 ** (np.arange(len(X))[::-1] / HALFLIFE)
  fast = (X.values * (w / w.sum())[:, None]).T @ X.values * 252
  for c in (cov, fast):  # quiet months are not low risk
    f = np.maximum(1, VOL_FLOOR / np.sqrt(np.diag(c)))
    c *= np.outer(f, f)
  m = spx.reindex(X.index).fillna(0)
  return dict(el=el, cov=cov, fast=fast, sd=np.sqrt(np.diag(cov)), beta=X.apply(lambda c: c.cov(m) / m.var()).values,
        ret12=(R[el].tail(252).sum() / (R[el].tail(252).std() * 252 ** .5)).values)


def risk_parity(C):
  """Equal risk contribution (Spinu's convex problem, cyclical coordinate descent)."""
  s = np.sqrt(np.diag(C))
  Q, n = C / np.outer(s, s), len(C)
  b, x = np.full(n, 1 / n), np.full(n, n ** -.5)
  for _ in range(300):
    old = x.copy()
    for i in range(n):
      c = Q[i] @ x - Q[i, i] * x[i]
      x[i] = (-c + np.sqrt(c * c + 4 * b[i])) / 2
    if np.abs(x - old).max() < 1e-9:
      break
  return x / s


def risk_gate(w, E, drawdown):
  """Every proposal passes through these limits: risk share, volatility, gross exposure, beta, drawdown."""
  w = np.clip(np.nan_to_num(w), 0, None)
  if w.sum() <= 0:
    return np.zeros(len(w)), ["empty"]
  hit, rs = [], w * E["sd"]
  rs = rs / rs.sum()
  cap = max(MAX_RISK_SHARE, 1.05 / (rs > 0).sum())
  free = np.ones(len(rs), bool)
  while (free & (rs > cap + 1e-9)).any():
    hit = ["risk share"]
    over = free & (rs > cap + 1e-9)
    rs[over], free = cap, free & ~over
    if rs[free].sum() <= 0:
      break
    rs[free] *= (1 - cap * (~free).sum()) / rs[free].sum()
  w = rs / E["sd"]
  risk = max(np.sqrt(w @ E["cov"] @ w), np.sqrt(max(w @ E["fast"] @ w, 1e-12)))  # the more cautious of two forecasts
  w = w * VOL_TARGET / risk
  if w.sum() > MAX_GROSS:
    w *= MAX_GROSS / w.sum(); hit.append("gross")
  if abs(w @ E["beta"]) > MAX_BETA:
    w *= MAX_BETA / abs(w @ E["beta"]); hit.append("beta")
  if drawdown > DD_SOFT:
    w *= 1 - (1 - DD_FLOOR) * min((drawdown - DD_SOFT) / (DD_HARD - DD_SOFT), 1); hit.append("drawdown")
  return w, hit


def allocate(E, rule):
  if rule == "equal":
    return np.ones(len(E["el"]))
  w = risk_parity(E["cov"])
  if rule == "trend_tilt":  # hold less of what has been losing
    s = E["ret12"]
    z = (s - s.mean()) / s.std() if s.std() > 0 else s * 0
    w = w * np.clip(1 + .5 * z, 0, 2)
  return w


# ---- K  EXECUTION


def sid(symbol):
  """Stable text key of a Symbol."""
  return str(symbol.id)


def daily_history(algo, symbols, start, fields=("close",), mode=None):
  """{field: table of days x sid} of finished daily bars from start until now."""
  kw = {} if mode is None else {"data_normalization_mode": mode}
  parts, symbols = {f: [] for f in fields}, list(symbols)
  for i in range(0, len(symbols), 100):
    df = algo.history(symbols[i:i + 100], start, algo.time, Resolution.DAILY, **kw)
    for f in fields:
      if df is None or len(df) == 0 or f not in df.columns:
        continue
      wide = df[f].unstack(level=0)
      wide.columns = [sid(c) if hasattr(c, "id") else str(c) for c in wide.columns]
      wide.index = pd.DatetimeIndex(wide.index).normalize()
      parts[f].append(wide.groupby(level=0).last())
  return {f: pd.concat(p, axis=1).sort_index() if p else pd.DataFrame() for f, p in parts.items()}


class PriceStore:
  """Local table of finished daily bars: loaded once, then only new days are appended."""

  def __init__(self, algo, named, start, fields=("close",), mode=None):
    self.algo, self.named, self.start, self.fields, self.mode = algo, dict(named), start, tuple(fields), mode
    self.data = {f: pd.DataFrame() for f in self.fields}

  def _fetch(self, names, start):
    key = {sid(self.named[n]): n for n in names}
    raw = daily_history(self.algo, [self.named[n] for n in names], start, self.fields, self.mode)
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


class ShortRate:
  """LEAN's built-in policy rate as a series. Each day is looked up only once."""

  def __init__(self, algo):
    self.model, self.known = algo.risk_free_interest_rate_model, {}

  def series(self, index):
    for d in index:
      if d not in self.known:
        self.known[d] = float(self.model.get_interest_rate(d.to_pydatetime()))
    return pd.Series([self.known[d] for d in index], index)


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

  def rebalance(self, targets, tag="", close_missing=True):
    """targets: {Symbol: weight}. Trades below MIN_TRADE of equity are skipped, unless they close a position."""
    if self.halted:
      return
    algo, plan, trades = self.algo, dict(targets), []
    equity = float(algo.portfolio.total_portfolio_value)
    if close_missing:
      for h in algo.portfolio.values():
        if h.invested and h.symbol not in plan:
          plan[h.symbol] = 0.0
    for symbol, w in plan.items():
      if not algo.securities.contains_key(symbol):
        continue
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
