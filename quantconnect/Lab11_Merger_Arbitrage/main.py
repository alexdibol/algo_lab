# LAB 11 - Merger arbitrage on 247 real US deals announced up to March 2017, stock deals hedged with the acquirer
# Source notebook: Lab_11_Merger_Arbitrage.ipynb. Data: the notebook's own deal table + daily bars incl. delisted companies.
from AlgorithmImports import *
import numpy as np
import pandas as pd
from deal_book import load, HazardPrior
from qc_toolkit import Executor


class MergerArbitrage(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2015, 3, 23)                               # the window covered by the deal table
        self.set_end_date(2017, 3, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.seed_initial_prices = True
        # spread_rule | every_deal | cash_deals | stock_deals | hazard
        self.rule = self.get_parameter("rule", "spread_rule")
        self.weight = self.get_parameter("weight", 0.02)                # per deal, sized once at entry
        self.gross_cap, self.every = 1.00, 5
        self.enter, self.leave = 0.04, -0.04                            # annualised excess return needed to buy / to be sold
        self.max_spread, self.min_break_loss, self.round_trip = 0.12, 0.10, 0.003

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.deals, self.active, self.book = load(), [], {}             # book: deal -> number of target shares
        self.lives, self.n_failed, self.hazard, self.count = [], 0, HazardPrior(), 0
        self.executor = Executor(self)
        self.schedule.on(self.date_rules.every_day(self.spy), self.time_rules.at(8, 0), self.morning)

    # ------------------------------------------------------------ securities
    def _subscribe(self, ticker, when):
        """Resolve the company that used this ticker on the announcement date (many were delisted or reused later)."""
        sid = SecurityIdentifier.generate_equity(ticker, Market.USA, mapping_resolve_date=when.to_pydatetime())
        symbol = Symbol(sid, ticker)
        self.add_security(symbol, Resolution.DAILY, data_normalization_mode=DataNormalizationMode.RAW)     # terms are in raw dollars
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
            self.log(f"{d.name} skipped: {e}")
            return False

    def _price(self, symbol):
        return float(self.securities[symbol].price) if symbol is not None and self.securities.contains_key(symbol) else 0.0

    # ------------------------------------------------------------ every morning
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
            if state != "live":                                        # completed, failed or superseded, and publicly known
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
        self.log(f"{d.name}: {tag}")

    def _short(self, d, ratio):
        return int(self.book[d] * ratio)

    def _hedge(self, d, today):
        """Keep the acquirer short equal to the exchange ratio in force (terms can be revised)."""
        want = -sum(self._short(x, x.offer(today)[1]) for x in self.book if x.acq_symbol == d.acq_symbol)
        move = want - int(self.portfolio[d.acq_symbol].quantity)
        if abs(move) > max(2, 0.02 * abs(want)):
            self.executor.send(d.acq_symbol, move, f"{d.name} hedge")

    # ------------------------------------------------------------ every fifth session: measure spreads, sell, buy
    def _decide(self, today):
        life = float(np.median(self.lives)) if len(self.lives) >= 10 else 140.0
        rf = float(self.risk_free_interest_rate_model.get_interest_rate(self.time))
        p, days = self.hazard.p_complete()
        ranked = []
        for d in self.active:
            price, acq = self._price(d.symbol), self._price(d.acq_symbol)
            cash, ratio = d.offer(today)
            if price <= 0 or (ratio > 0 and acq <= 0) or d.closes_seen < 2:      # wait one full session after the news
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
        for symbol, event in data.delistings.items():                   # the target has left the exchange
            if event.type == DelistingType.WARNING:
                self.log(f"{symbol.value} is being delisted")
