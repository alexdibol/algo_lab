"""Trading-cost parameters measured from the last days of minute quotes and trades, and the cost of a child order."""
import numpy as np

BUCKET, PER_DAY = 5, 78                                    # five-minute buckets, 78 in a regular session
PERMANENT, HALF_LIFE = 0.40, 5.0                           # share of impact that never fades; minutes for the rest to halve


class MarketMemory:
    """Rolling 20-day record: volume, move and spread of every five-minute bucket, and signed minute flow."""

    def __init__(self, days=20):
        self.days, self.history, self.flow = days, [], []
        self.reset()

    def reset(self):
        self.vol, self.move, self.spread = np.zeros(PER_DAY), np.zeros(PER_DAY), np.full(PER_DAY, np.nan)
        self.last, self.today_flow = None, []

    def add_minute(self, minute, close, volume, spread):
        """minute: minutes since 09:30 at the END of the bar."""
        k = min((minute - 1) // BUCKET, PER_DAY - 1)
        self.vol[k] += volume
        if self.last is not None:
            d = close - self.last
            self.move[k] += d
            self.today_flow.append((np.sign(d) * volume, d))              # tick rule on minute bars
        self.spread[k] = spread if not np.isfinite(self.spread[k]) else 0.8 * self.spread[k] + 0.2 * spread
        self.last = close

    def end_day(self):
        if self.vol.sum() > 0:
            self.history = (self.history + [(self.vol, self.move, self.spread)])[-self.days:]
            self.flow = (self.flow + [np.array(self.today_flow)])[-self.days:]
        self.reset()

    @property
    def ready(self):
        return len(self.history) >= 10

    def calibrate(self):
        """What the desk knows before the order arrives."""
        vol = np.array([h[0] for h in self.history])
        f = np.concatenate([x for x in self.flow if len(x)])
        x, y = f[:, 0] - f[:, 0].mean(), f[:, 1] - f[:, 1].mean()
        slope = float((x * y).sum() / max((x * x).sum(), 1e-9))           # Kyle's lambda, $ per share of net flow
        return dict(profile=vol.mean(0), sigma=float(np.array([h[1] for h in self.history]).std()),
                    half_spread=float(np.nanmean([h[2] for h in self.history]) / 2), lam=max(slope, 1e-10))


class ImpactState:
    """Permanent and decaying price impact left behind by our own earlier child orders ($ per share)."""

    def __init__(self, lam):
        self.lam, self.perm, self.temp = lam, 0.0, 0.0
        self.decay = 0.5 ** (BUCKET / HALF_LIFE)

    def charge(self, shares):
        """Average extra price paid on this child, then update the state."""
        now = self.perm + self.temp + 0.5 * self.lam * shares
        self.perm += PERMANENT * self.lam * shares
        self.temp = (self.temp + (1 - PERMANENT) * self.lam * shares) * self.decay
        return now
