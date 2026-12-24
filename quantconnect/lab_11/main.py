# ==============================================================================
# ALGO TRADING LABS
# Laboratory 11: Merger arbitrage
# Implementation V2.0 (single file, AEGIS V4 architecture)
# Source notebook: Lab_11_Merger_Arbitrage.ipynb
# Strategy: buy targets whose spread pays 4% a year over cash and is not above 12%; short the acquirer in stock deals
# Data: the notebook's 247 deals, daily bars incl. delisted companies
# Libraries: listed in section F
# Approximation: QuantConnect has no deal feed, so the terms are in this file and the test covers March 2015 to March 2017 only
# Approximation: the random-forest and Claude reviews are not included
# ==============================================================================
from AlgorithmImports import *
from QuantConnect.Algorithm import QCAlgorithm
from datetime import datetime, timedelta
from builtins import Exception  # LEAN may replace it with the .NET class


# ---- C, D  ALGORITHM CLASS AND INITIALIZATION
class Lab11MergerArbitrage(QCAlgorithm):

    def initialize(self):
        self.report = LabReport(self)  # the first message says which file is running
        versions = _load_scientific_libraries()
        self.set_start_date(*BACKTEST_START)
        self.set_end_date(*BACKTEST_END)
        self.set_cash(INITIAL_CAPITAL)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        # spread_rule | every_deal | cash_deals | stock_deals | hazard
        self.rule = self.get_parameter("rule", RULE)
        self.weight = self.get_parameter("weight", WEIGHT)
        self.gross_cap, self.every = GROSS_CAP, DECIDE_EVERY
        self.enter, self.leave = ENTER_YIELD, LEAVE_YIELD
        self.max_spread, self.min_break_loss, self.round_trip = MAX_SPREAD, MIN_BREAK_LOSS, ROUND_TRIP

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.deals, self.active, self.book = load(), [], {}  # book: deal -> number of target shares
        self.lives, self.n_failed, self.hazard, self.count = [], 0, HazardPrior(), 0
        self.executor = Executor(self, self.report)
        self.schedule.on(self.date_rules.every_day(self.spy), self.time_rules.at(8, 0), self.morning)
        self.report.ready(self.spy, versions)

    # --- securities
    def _subscribe(self, ticker, when):
        """Resolve the company that used this ticker on the announcement date (many were delisted or reused later)."""
        sid = SecurityIdentifier.generate_equity(ticker, Market.USA, mapping_resolve_date=when.to_pydatetime())
        symbol = Symbol(sid, ticker)
        self.add_security(symbol, Resolution.DAILY, data_normalization_mode=DataNormalizationMode.RAW)  # terms are in raw dollars
        return symbol

    def _announce(self, d):
        try:
            d.symbol = self._subscribe(d.ticker, d.announced)
            if d.acq:
                d.acq_symbol = self._subscribe(d.acq, d.announced)
            h = self.history([d.symbol], (d.announced - timedelta(days=24)).to_pydatetime(), d.announced.to_pydatetime(), Resolution.DAILY,
                             data_normalization_mode=DataNormalizationMode.RAW)
            closes = h["close"] if h is not None and len(h) else pd.Series(dtype=float)
            # price ten sessions before the news: where the target would trade without the deal
            d.unaffected = float(closes.iloc[max(0, len(closes) - 11)]) if len(closes) else np.nan
            return True
        except Exception as e:
            self.report.count("deals skipped")
            self.report.note(f"{d.name} skipped: {str(e)[:100]}")
            return False

    def _price(self, symbol):
        return float(self.securities[symbol].price) if symbol is not None and self.securities.contains_key(symbol) else 0.0

    # --- every morning
    def morning(self):
        if self.executor.halted:
            return
        today = pd.Timestamp(self.time).normalize()
        while self.deals and self.deals[0].announced < today:
            d = self.deals.pop(0)
            if self._announce(d):
                self.active.append(d)
        for d in list(self.active):
            d.closes_seen += 1
            state = d.status(today)
            if state != "live":  # completed, failed or superseded, and publicly known
                life = d.life_if_done(today)
                if life:
                    self.lives.append(life)
                self.n_failed += state == "F"
                self._exit(d, {"C": "completed", "F": "FAILED", "S": "superseded"}.get(state, state))
                self.active.remove(d)
            elif d in self.book and d.acq_symbol is not None:
                self._hedge(d, today)
        self.count += 1
        if (self.count - 1) % self.every == 0:
            self._decide(today)
        self.plot("Book", "Deals held", len(self.book))

    def _exit(self, d, tag):
        if self.book.pop(d, None) is None:
            return
        for symbol in (d.symbol, d.acq_symbol):
            if symbol is not None and self.portfolio[symbol].invested:
                shared = sum(self._short(x, x.offer(pd.Timestamp(self.time).normalize())[1]) for x in self.book if x.acq_symbol == symbol)
                self.executor.send(symbol, -self.portfolio[symbol].quantity - shared, f"{d.name} {tag}")
        self.report.count(f"exits {tag}")
        if tag == "FAILED":
            self.report.note(f"{d.name}: {tag}")

    def _short(self, d, ratio):
        return int(self.book[d] * ratio)

    def _hedge(self, d, today):
        """Keep the acquirer short equal to the exchange ratio in force (terms can be revised)."""
        want = -sum(self._short(x, x.offer(today)[1]) for x in self.book if x.acq_symbol == d.acq_symbol)
        move = want - int(self.portfolio[d.acq_symbol].quantity)
        if abs(move) > max(2, 0.02 * abs(want)):
            self.executor.send(d.acq_symbol, move, f"{d.name} hedge")

    # --- every fifth session: measure spreads, sell, buy
    def _decide(self, today):
        life = float(np.median(self.lives)) if len(self.lives) >= 10 else 140.0
        rf = float(self.risk_free_interest_rate_model.get_interest_rate(self.time))
        p, days = self.hazard.p_complete()
        ranked = []
        for d in self.active:
            price, acq = self._price(d.symbol), self._price(d.acq_symbol)
            cash, ratio = d.offer(today)
            if price <= 0 or (ratio > 0 and acq <= 0) or d.closes_seen < 2:  # wait one full session after the news
                continue
            spread = (cash + ratio * acq) / price - 1
            left = max(life - (today - d.announced).days, 30) / 365
            annual = spread / left - rf
            if self.rule == "hazard":
                brk = min(d.unaffected if np.isfinite(d.unaffected) else 9e9, (1 - self.min_break_loss) * price) / price - 1
                annual = (p * spread + (1 - p) * brk - self.round_trip) * 365 / max(days, 20) - rf
                if d in self.book and annual < self.leave:
                    self._exit(d, "no longer attractive")
                    continue
            ok = {"every_deal": True, "cash_deals": d.is_cash, "stock_deals": not d.is_cash, "hazard": annual >= self.enter,
                  "spread_rule": annual >= self.enter and spread <= self.max_spread}[self.rule]
            if ok and d not in self.book:
                ranked.append((annual, d, price, ratio))
        equity = float(self.portfolio.total_portfolio_value)
        gross = sum(q * self._price(d.symbol) for d, q in self.book.items()) / equity
        for annual, d, price, ratio in sorted(ranked, key=lambda x: -x[0]):
            if gross + self.weight > self.gross_cap:
                break
            shares = int(self.weight * equity / price)
            if shares > 0 and self.executor.send(d.symbol, shares, f"{d.name} {annual:+.0%} a year"):
                self.book[d] = shares
                gross += self.weight
                if ratio > 0:
                    self._hedge(d, today)
        # what happened in the deal-weeks observed so far feeds the hazard rule (outcomes that are public only)
        self.hazard.weeks += len(self.active)
        self.hazard.done = len(self.lives)
        self.hazard.broken = self.n_failed

    def on_data(self, data):
        for symbol, event in data.delistings.items():  # the target has left the exchange
            if event.type == DelistingType.WARNING:
                self.report.count("delistings")

    def on_order_event(self, event):
        self.report.on_order(event)

    def on_end_of_algorithm(self):
        self.report.finish()


# ---- E  CONFIGURATION: every number that shapes the strategy
LAB = {"id": "LAB 11",
       "name": "Merger arbitrage",
       "version": "V2.0",
       "trading": "deals checked daily, new positions every 5 sessions",
       "training": "hazard estimates updated weekly (optional rule)",
       "window": "all resolved deals",
       "universe": "247 deals",
       "data": "daily bars, deal table in this file"}
BACKTEST_START = (2015, 3, 23)  # the window covered by the deal table
BACKTEST_END = (2017, 3, 31)
INITIAL_CAPITAL = 1_000_000
MAX_ORDERS = 9500  # free accounts stop at 10,000; the rest is kept for closing positions
MIN_TRADE = 0.002  # smallest trade, as a share of equity
LOG_LIMIT = 9000  # bytes; free accounts keep 10 KB of logs per backtest
# Project parameters with the same name in lower case override these
RULE = "spread_rule"
WEIGHT = 0.02  # per deal, sized once at entry
# Fixed settings
GROSS_CAP, DECIDE_EVERY = 1.00, 5
ENTER_YIELD, LEAVE_YIELD = 0.04, -0.04  # annualised excess return needed to buy / to be sold
MAX_SPREAD, MIN_BREAK_LOSS, ROUND_TRIP = 0.12, 0.10, 0.003


# ---- F  DEFERRED SCIENTIFIC LIBRARIES


def _load_scientific_libraries():
    """Import inside initialize() and name the library that fails. Returns the versions for the log."""
    global np, pd
    step = ""
    try:
        step = "NumPy"
        import numpy as np
        step = "Pandas"
        import pandas as pd
    except Exception as exc:
        raise RuntimeError(f"{step} dependency failed: {exc}") from exc
    import importlib
    return [f"{m} {importlib.import_module(m).__version__}" for m in ("numpy", "pandas")]


# ---- G  DEAL TERMS AS KNOWN EACH DAY
# Deal terms as they were known on each day, and the arithmetic of a merger spread.
COLS = ["ticker", "acquirer", "acq", "announced", "cash", "ratio", "outcome", "resolved", "revisions"]


class Deal:
    def __init__(self, line):
        d = dict(zip(COLS, line.split("|")))
        self.ticker, self.name, self.acq = d["ticker"], f"{d['ticker']}/{d['acquirer']}", d["acq"]
        self.announced = pd.Timestamp(d["announced"])
        self.terms = [(self.announced, float(d["cash"]), float(d["ratio"]))]
        for r in filter(None, d["revisions"].split(";")):
            when, cash, ratio = r.split(":")
            self.terms.append((pd.Timestamp(when), float(cash), float(ratio)))
        self._outcome, self._resolved = d["outcome"], pd.Timestamp(d["resolved"]) if d["resolved"] else pd.NaT
        self.is_cash = all(t[2] == 0 for t in self.terms)
        self.symbol = self.acq_symbol = self.unaffected = None  # filled when the deal is announced
        self.closes_seen = 0

    def offer(self, today):
        """Cash and exchange ratio in force before today's open."""
        known = [t for t in self.terms if t[0] < today]
        return known[-1][1], known[-1][2]

    def status(self, today):
        """'live' until the resolution has become public; only then the outcome letter."""
        return self._outcome if pd.notna(self._resolved) and self._resolved < today else "live"

    def life_if_done(self, today):
        return (self._resolved - self.announced).days if self.status(today) in ("C", "S") else None


def load():
    return sorted((Deal(r) for r in DEALS_RAW.strip().splitlines()), key=lambda d: (d.announced, d.ticker))


class HazardPrior:
    """Weekly completion and break hazards: observed deal-weeks blended with the notebook's prior (6% break share, 20 weeks)."""

    def __init__(self):
        self.weeks, self.done, self.broken = 0, 0, 0
        self.pc, self.pb = (1 - 0.06) / 20, 0.06 / 20

    def p_complete(self):
        hc = (self.done + self.pc * 100) / (self.weeks + 100)
        hb = (self.broken + self.pb * 1000) / (self.weeks + 1000)
        return hc / (hc + hb), 7 / (hc + hb)  # probability of closing, expected days to an end


# ---- G  DEAL TABLE
# Deal terms compiled by hand from public announcements in the notebook.
#
# ticker | acquirer | acquirer ticker | announced | cash per share | exchange ratio | outcome | resolved | revisions (date:cash:ratio)
# outcome C completed  F failed  S superseded  P pending. No row is read before its announcement date, and
# 'outcome' and 'resolved' are not used before the resolution date.
DEALS_RAW = """
BHI|Halliburton|HAL|2014-11-17|19|1.12|F|2016-05-01|
ODP|Staples|SPLS|2015-02-04|7.25|0.2188|F|2016-05-10|
CI|Anthem|ANTM|2015-07-24|103.40|0.5152|F|2017-02-14|
HUM|Aetna|AET|2015-07-03|125|0.8375|F|2017-02-14|
WMB|Energy|ETE|2015-09-28|8|1.5274|F|2016-06-29|
AGN|Pfizer|PFE|2015-11-23|0|11.3|F|2016-04-06|
TWC|Comcast|CMCSA|2014-02-13|0|2.875|F|2015-04-24|
HE|NextEra|NEE|2014-12-03|8.50|0.2413|F|2016-07-18|
KLAC|Lam|LRCX|2015-10-21|32|0.5|F|2016-10-05|
MDP|Media|MEG|2015-09-08|34.57|1.5214|F|2016-01-27|
VSLR|SunEdison||2015-07-20|16.50|0|F|2016-03-08|2015-12-09:14.50:0
PRE|Axis|AXS|2015-01-26|11.50|2.18|S|2015-08-03|2015-05-04:17.50:2.18
PMCS|Skyworks||2015-10-05|10.50|0|S|2015-11-24|2015-10-30:11.60:0
PLCM|Mitel|MITL|2016-04-15|3.12|1.31|S|2016-07-08|
PBY|Bridgestone||2015-10-26|15.00|0|S|2015-12-30|2015-12-11:15.50:0;2015-12-24:17.00:0
PMCS|Microsemi|MSCC|2015-11-24|9.22|0.0771|C|2016-01-15|
PLCM|Siris||2016-07-08|12.50|0|C|2016-09-27|
PBY|Icahn||2015-12-30|18.50|0|C|2016-02-04|
PRE|Exor||2015-08-03|140.50|0|C|2016-03-18|
TWC|Charter|CHTR|2015-05-26|100|0.5409|C|2016-05-18|
FDO|Dollar|DLTR|2014-07-28|59.60|0.2484|C|2015-07-06|
DTV|AT&T|T|2014-05-18|28.50|1.892|C|2015-07-24|
HCBK|M&T|MTB|2012-08-27|0|0.08403|C|2015-11-01|
SIAL|Merck||2014-09-22|140|0|C|2015-11-18|
TRW|ZF||2014-09-15|105.60|0|C|2015-05-15|
CNL|Macquarie||2014-10-20|55.37|0|C|2016-04-13|
POM|Exelon||2014-04-30|27.25|0|C|2016-03-23|
ADVS|SS&C||2015-02-02|44.25|0|C|2015-07-08|
HSP|Pfizer||2015-02-05|90|0|C|2015-09-03|
XLS|Harris|HRS|2015-02-06|16.625|0.1025|C|2015-05-29|
OWW|Expedia||2015-02-12|12|0|C|2015-09-17|
ELX|Avago||2015-02-25|8|0|C|2015-05-05|
PPO|Asahi||2015-02-23|60.50|0|C|2015-08-26|
MVNR|Mitel|MITL|2015-03-02|11.08|0.675|C|2015-04-29|
FSL|NXP|NXPI|2015-03-02|6.25|0.3521|C|2015-12-07|
ARUN|Hewlett-Packard||2015-03-02|24.67|0|C|2015-05-19|
PCYC|AbbVie||2015-03-04|261.25|0|C|2015-05-26|
RTI|Alcoa|AA|2015-03-09|0|2.8315|C|2015-07-23|
LTM|Leonard||2015-03-16|72.10|0|C|2015-06-10|
VTSS|Microsemi||2015-03-18|5.28|0|C|2015-04-28|
CTRX|UnitedHealth||2015-03-30|61.50|0|C|2015-07-23|
ASPX|Teva||2015-03-30|101|0|C|2015-05-05|
HPTX|Horizon||2015-03-30|46|0|C|2015-05-07|
INFA|Permira||2015-04-07|48.75|0|C|2015-08-06|
EXL|Blackstone||2015-04-10|15.85|0|C|2015-07-31|
AEC|Brookfield||2015-04-22|28.75|0|C|2015-08-07|
IGTE|Capgemini||2015-04-27|48|0|C|2015-07-01|
OVTI|Hua||2015-04-30|29.75|0|C|2016-01-28|
GEVA|Alexion|ALXN|2015-05-06|115|0.6581|C|2015-06-22|
MCRL|Microchip||2015-05-07|14|0|C|2015-08-03|
QLTY|Apax||2015-05-07|16|0|C|2015-08-18|
ROSE|Noble|NBL|2015-05-11|0|0.542|C|2015-07-20|
AOL|Verizon||2015-05-12|50|0|C|2015-06-23|
PLL|Danaher||2015-05-13|127.20|0|C|2015-08-31|
ANN|Ascena|ASNA|2015-05-18|37.34|0.68|C|2015-08-21|
GTI|Brookfield||2015-05-18|5.05|0|C|2015-08-17|
OCR|CVS||2015-05-21|98|0|C|2015-08-18|
RALY|CA||2015-05-27|19.50|0|C|2015-07-08|
BRCM|Avago|AVGO|2015-05-28|27.25|0.2189|C|2016-02-01|
ALTR|Intel||2015-06-01|54|0|C|2015-12-28|
OMG|Apollo||2015-06-01|34|0|C|2015-10-28|
HCC|Tokio||2015-06-10|78|0|C|2015-10-27|
TRAK|Cox||2015-06-15|63.25|0|C|2015-10-01|
KYTH|Allergan||2015-06-17|75|0|C|2015-10-01|
HME|Lone||2015-06-22|75.23|0|C|2015-10-07|
TW|Willis|WSH|2015-06-30|4.87|2.6490|C|2016-01-04|2015-11-19:10.00:2.6490
CB|ACE|ACE|2015-07-01|62.93|0.6019|C|2016-01-14|
XOOM|PayPal||2015-07-01|25|0|C|2015-11-12|
HNT|Centene|CNC|2015-07-02|28.25|0.622|C|2016-03-24|
MWE|MPLX|MPLX|2015-07-13|3.37|1.09|C|2015-12-04|2015-11-10:5.21:1.09;2015-11-16:6.20:1.09
REMY|BorgWarner||2015-07-13|29.50|0|C|2015-11-10|
RCPT|Celgene||2015-07-14|232|0|C|2015-08-27|
THOR|St.||2015-07-22|63.50|0|C|2015-10-08|
SFG|Meiji||2015-07-24|115|0|C|2016-03-07|
CYT|Solvay||2015-07-29|75.25|0|C|2015-12-09|
IPCM|TeamHealth||2015-08-04|80.25|0|C|2015-11-23|
MRGE|IBM||2015-08-06|7.13|0|C|2015-10-13|
PCP|Berkshire||2015-08-10|235|0|C|2016-01-29|
SYA|Sumitomo||2015-08-11|32|0|C|2016-02-01|
HILL|Seagate||2015-08-18|9.75|0|C|2015-10-06|
STNR|Catterton||2015-08-21|65|0|C|2015-12-09|
GAS|Southern||2015-08-24|66|0|C|2016-07-01|
CAM|Schlumberger|SLB|2015-08-26|14.44|0.716|C|2016-04-01|
PSEM|Diodes||2015-09-03|17|0|C|2015-11-24|2015-11-06:17.75:0
TE|Emera||2015-09-04|27.55|0|C|2016-07-01|
BEE|Blackstone||2015-09-08|14.25|0|C|2015-12-11|
CNW|XPO||2015-09-09|47.60|0|C|2015-10-30|
PGI|Siris||2015-09-10|14|0|C|2015-12-08|
SLH|Vista||2015-09-13|55.85|0|C|2016-03-03|
SIRO|Dentsply|XRAY|2015-09-15|0|1.8142|C|2016-02-29|
CVC|Altice||2015-09-17|34.90|0|C|2016-06-21|
RENT|comScore|SCOR|2015-09-29|0|1.15|C|2016-01-29|
EZCH|Mellanox||2015-09-30|25.50|0|C|2016-02-23|
BMR|Blackstone||2015-10-08|23.75|0|C|2016-01-27|
UTIW|DSV||2015-10-09|7.10|0|C|2016-01-22|
EMC|Dell|VMW|2015-10-12|24.05|0.111|C|2016-09-07|
WPP|SCA||2015-10-13|10.25|0|C|2016-01-21|
SNDK|Western|WDC|2015-10-21|67.50|0.2387|C|2016-05-12|
SWI|Silver||2015-10-21|60.10|0|C|2016-02-05|
PNY|Duke||2015-10-26|60|0|C|2016-10-03|
DMND|Snyder's-Lance|LNCE|2015-10-28|12.50|0.775|C|2016-02-29|
FNFG|KeyCorp|KEY|2015-10-30|2.30|0.680|C|2016-08-01|
CTCT|Endurance||2015-11-02|32|0|C|2016-02-09|
MDAS|Pamplona||2015-11-02|31.35|0|C|2016-01-27|
DYAX|Shire||2015-11-02|37.30|0|C|2016-01-22|
HTCH|TDK||2015-11-02|3.62|0|C|2016-10-05|
KING|Activision||2015-11-03|18|0|C|2016-02-23|
AWAY|Expedia|EXPE|2015-11-04|10.15|0.2065|C|2015-12-15|
ZSPH|AstraZeneca||2015-11-06|90|0|C|2015-12-17|
FGL|Anbang||2015-11-09|26.80|0|P||
OCAT|Astellas||2015-11-10|8.50|0|C|2016-02-10|
RNDY|Kroger||2015-11-11|3.60|0|C|2015-12-18|
HOT|Marriott|MAR|2015-11-16|2.00|0.92|C|2016-09-23|2016-03-21:21.00:0.80
ARG|Air||2015-11-17|143|0|C|2016-05-23|
FCS|ON||2015-11-18|20|0|C|2016-09-19|
TSYS|Comtech||2015-11-23|5|0|C|2016-02-23|
BDBD|Pinnacle||2015-11-24|11|0|C|2016-01-15|
WIBC|BBCN|BBCN|2015-12-07|0|0.7034|C|2016-07-29|
GMCR|JAB||2015-12-07|92|0|C|2016-03-03|
BLT|American||2015-12-10|10|0|C|2016-04-12|
JAH|Newell|NWL|2015-12-14|21|0.862|C|2016-04-15|
IRC|DRA||2015-12-15|10.60|0|C|2016-03-30|
HPY|Global|GPN|2015-12-15|53.28|0.6687|C|2016-04-25|
AFFX|Thermo||2016-01-08|14|0|C|2016-03-31|
BXLT|Shire|SHPG|2016-01-11|18|0.1482|C|2016-06-03|
ATML|Microchip||2016-01-19|8.15|0|C|2016-04-04|
TLMR|Chemical|CHFC|2016-01-26|1.61|0.4725|C|2016-08-31|
FMER|Huntington|HBAN|2016-01-26|5.00|1.72|C|2016-08-16|
MEG|Nexstar|NXST|2016-01-27|10.55|0.1249|C|2017-01-17|
ALR|Abbott||2016-02-01|56|0|P||
STR|Dominion||2016-02-01|25|0|C|2016-09-16|
LF|VTech||2016-02-05|1.00|0|C|2016-04-04|
APOL|Apollo||2016-02-08|9.50|0|C|2017-02-01|2016-05-01:10.00:0
EDE|Algonquin||2016-02-09|34|0|C|2017-01-01|
ADT|Apollo||2016-02-16|42|0|C|2016-05-02|
IM|Tianjin||2016-02-17|38.90|0|C|2016-12-05|
NEWP|MKS||2016-02-23|23|0|C|2016-04-29|
POWR|Southern||2016-02-24|18.75|0|C|2016-05-09|
RSE|Brookfield||2016-02-25|18.25|0|C|2016-07-06|
CKP|CCL||2016-03-02|10.15|0|C|2016-05-13|
CKEC|AMC||2016-03-03|30|0|C|2016-12-21|2016-07-25:33.06:0
TUMI|Samsonite||2016-03-04|26.75|0|C|2016-08-01|
TFM|Apollo||2016-03-14|28.50|0|C|2016-04-27|
RSTI|Coherent||2016-03-16|32.50|0|C|2016-11-07|
CPGX|TransCanada||2016-03-17|25.50|0|C|2016-07-01|
VAL|Sherwin-Williams||2016-03-20|113|0|P||
VA|Alaska||2016-04-04|57|0|C|2016-12-14|
RKUS|Brocade|BRCD|2016-04-04|6.45|0.75|C|2016-05-27|
AFOP|Corning||2016-04-07|18.50|0|C|2016-06-06|
HTS|Annaly|NLY|2016-04-11|5.55|0.9894|C|2016-07-12|
CVT|Vista||2016-04-18|36|0|C|2016-11-29|
LXK|Apex||2016-04-19|40.50|0|C|2016-11-29|
EXAM|Leonard||2016-04-27|35.05|0|C|2016-07-27|
DWA|Comcast||2016-04-28|41|0|C|2016-08-22|
STJ|Abbott|ABT|2016-04-28|46.75|0.8708|C|2017-01-04|
TXTR|Oracle||2016-04-28|26|0|C|2016-06-10|
OPWR|Oracle||2016-05-02|10.30|0|C|2016-06-14|
KKD|JAB||2016-05-09|21|0|C|2016-07-27|
ANAC|Pfizer||2016-05-16|99.25|0|C|2016-06-24|
MRD|Range|RRC|2016-05-16|0|0.375|C|2016-09-16|
SAAS|NICE||2016-05-18|14|0|C|2016-11-14|
MESG|Siris||2016-05-23|25|0|C|2016-08-19|
XNPT|Arbor||2016-05-23|7.03|0|C|2016-07-05|
FEIC|Thermo||2016-05-27|107.50|0|C|2016-09-19|
CPXX|Jazz||2016-05-31|30.25|0|C|2016-07-12|
MKTO|Vista||2016-05-31|35.25|0|C|2016-08-16|
WR|Great|GXP|2016-05-31|51|0.2709|P||
DWRE|Salesforce||2016-06-01|75|0|C|2016-07-11|
QLIK|Thoma||2016-06-02|30.50|0|C|2016-08-22|
TLN|Riverstone||2016-06-03|14|0|C|2016-12-06|
LDRH|Zimmer||2016-06-07|37|0|C|2016-07-13|
AXLL|Westlake||2016-06-10|33|0|C|2016-08-31|
LNKD|Microsoft||2016-06-13|196|0|C|2016-12-08|
RDEN|Revlon||2016-06-16|14|0|C|2016-09-07|
ASEI|OSI||2016-06-21|37|0|C|2016-09-09|
HTWR|Medtronic||2016-06-27|58|0|C|2016-08-23|
DRII|Apollo||2016-06-29|30.25|0|C|2016-09-02|
PVTB|CIBC|CM|2016-06-29|18.80|0.3657|P||2017-03-30:24.20:0.4176
NTK|Melrose||2016-07-06|86|0|C|2016-08-31|
AVG|Avast||2016-07-07|25|0|C|2016-09-30|
WWAV|Danone||2016-07-07|56.25|0|P||
SGNT|Nichi-Iko||2016-07-11|21.75|0|C|2016-08-29|
JOY|Komatsu||2016-07-21|28.30|0|P||
RLYP|Galenica||2016-07-21|32|0|C|2016-09-01|
OUTR|Apollo||2016-07-25|52|0|C|2016-09-27|
LLTC|Analog|ADI|2016-07-26|46|0.2321|C|2017-03-10|
EPIQ|OMERS||2016-07-27|16.50|0|C|2016-09-30|
SQNM|LabCorp||2016-07-27|2.40|0|C|2016-09-07|
N|Oracle||2016-07-28|109|0|C|2016-11-07|
FLTX|Verizon||2016-08-01|60|0|C|2016-11-07|
SCTY|Tesla|TSLA|2016-08-01|0|0.110|C|2016-11-21|
SZMK|Vector||2016-08-03|3.90|0|C|2016-09-27|
MFRM|Steinhoff||2016-08-07|64|0|C|2016-09-16|
EVER|TIAA||2016-08-08|19.50|0|P||
MWW|Randstad||2016-08-09|3.40|0|C|2016-11-01|
PGND|EQT||2016-08-09|40.50|0|C|2016-10-21|
PPS|Mid-America|MAA|2016-08-15|0|0.71|C|2016-12-01|
GK|Cintas||2016-08-16|97.50|0|C|2017-03-21|
SEMI|GlobalWafers||2016-08-18|12|0|C|2016-12-02|
MDVN|Pfizer||2016-08-22|81.50|0|C|2016-09-28|
RAX|Apollo||2016-08-26|32|0|C|2016-11-03|
ININ|Genesys||2016-08-31|60.50|0|C|2016-12-01|
SE|Enbridge|ENB|2016-09-06|0|0.984|C|2017-02-27|
CPHD|Danaher||2016-09-06|53|0|C|2016-11-04|
RPTP|Horizon||2016-09-12|9|0|C|2016-10-25|
ISIL|Renesas||2016-09-13|22.50|0|C|2017-02-24|
VTAE|Allergan||2016-09-14|21|0|C|2016-10-25|
MON|Bayer||2016-09-14|128|0|P||
BLOX|Vista||2016-09-19|26.50|0|C|2016-11-07|
DTSI|Tessera||2016-09-20|42.50|0|C|2016-12-01|
WCIC|Lennar||2016-09-22|23.50|0|C|2017-02-10|
CHMT|Lanxess||2016-09-26|33.50|0|P||
CAB|Bass||2016-10-03|65.50|0|P||
ENH|Sompo||2016-10-05|93|0|C|2017-03-28|
BEAV|Rockwell|COL|2016-10-23|34.10|0.3101|P||
TWX|AT&T|T|2016-10-22|53.75|1.437|P||
GNW|China||2016-10-23|5.43|0|P||
LVLT|CenturyLink|CTL|2016-10-31|26.50|1.4286|P||
BRCD|Broadcom||2016-11-02|12.75|0|P||
IQNT|GTCR||2016-11-02|23|0|C|2017-02-10|
NILE|Bain||2016-11-07|40.75|0|C|2017-02-17|
TUBE|Adobe||2016-11-10|14|0|C|2016-12-19|
HAR|Samsung||2016-11-14|112|0|C|2017-03-10|
MENT|Siemens||2016-11-14|37.25|0|C|2017-03-30|
EQY|Regency|REG|2016-11-14|0|0.45|C|2017-03-01|
HW|Boral||2016-11-20|24.25|0|P||
LOCK|Symantec||2016-11-20|24|0|C|2017-02-09|
CLC|Parker||2016-12-01|83|0|C|2017-02-28|
VASC|Teleflex||2016-12-02|56|0|C|2017-02-17|
IL|Synchronoss||2016-12-06|13|0|C|2017-01-19|
INVN|TDK||2016-12-21|13|0|P||
NSR|Golden||2016-12-14|33.50|0|P||
MJN|Reckitt||2017-02-10|90|0|P||
RAD|Walgreens||2015-10-27|9|0|P||2017-01-30:6.50:0
WOOF|Mars||2017-01-09|93|0|P||
ARIA|Takeda||2017-01-09|24|0|C|2017-02-16|
CLCD|Eli||2017-01-18|46.50|0|C|2017-03-01|
AWH|Fairfax||2016-12-19|54|0|P||
CEB|Gartner|IT|2017-01-05|54|0.2284|P||
SCAI|UnitedHealth||2017-01-09|57|0|C|2017-03-24|
CYNO|Hologic||2017-02-14|66|0|C|2017-03-22|
KFX|Lexmark||2015-03-24|11|0|C|2015-05-21|
ICEL|Fujifilm||2015-03-30|16.50|0|C|2015-05-01|
ZEP|New||2015-04-08|20.05|0|C|2015-06-26|
PKT|Francisco||2015-04-22|11.50|0|C|2015-06-05|
AEPI|Berry|BERY|2016-08-25|55|1.25055|C|2017-01-20|
ACAT|Textron||2017-01-25|18.50|0|C|2017-03-06|
"""


# ---- K  EXECUTION


def sid(symbol):
    """Stable text key of a Symbol."""
    return str(symbol.id)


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
