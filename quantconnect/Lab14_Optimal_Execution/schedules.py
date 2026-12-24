"""Five ways to slice a parent order. A decision for bucket k only sees buckets that are already finished."""
import numpy as np


def almgren_chriss(X, T, urgency):
    """Almgren and Chriss (2000). urgency = kappa x T: 0 is TWAP, larger values trade earlier to cut risk."""
    if urgency < 1e-6:
        return np.full(T, X / T)
    j = np.arange(T + 1)
    left = X * np.sinh(urgency * (1 - j / T)) / np.sinh(urgency)
    return -np.diff(left)


class Schedule:
    def __init__(self, name, X, expected, urgency=1.5):
        """expected: volume forecast for each bucket of the order window, made before the order starts."""
        self.name, self.X, self.left, self.expected, self.T = name, float(X), float(X), expected, len(expected)
        self.rate = X / expected.sum()
        self.base = {"twap": np.full(self.T, X / self.T), "vwap": X * expected / expected.sum(),
                     "ac": almgren_chriss(X, self.T, urgency)}.get(name)

    def child(self, k, seen_today, expected_today):
        """seen_today / expected_today: realised and forecast volume of the finished buckets since the open."""
        if k >= self.T - 1:
            n = self.left                                                # must finish
        elif self.name == "pov":
            n = self.rate * float(np.mean(seen_today[-3:])) if len(seen_today) else self.rate * self.expected[k]
            if k >= self.T - 4:
                n = max(n, self.left / (self.T - k))                     # completion rule near the end
        elif self.name == "vwap_adaptive":
            long = seen_today.sum() / max(expected_today.sum(), 1.0)
            short = seen_today[-3:].sum() / max(expected_today[-3:].sum(), 1.0)
            now = (0.5 * long + 0.5 * short) * self.expected[k]
            later = long * self.expected[k + 1:].sum()
            n = self.left * now / max(now + later, 1e-9)
        else:
            rest = self.base[k:].sum()
            n = self.left * self.base[k] / rest if rest > 0 else 0.0
        n = float(np.clip(n, 0, self.left))
        self.left -= n
        return n
