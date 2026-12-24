"""One pair during its six-month trading window: open at 2 sd, close at the mean, stop at 4 sd."""
import numpy as np


class PairTrade:
    def __init__(self, row, method, entry=2.0, exit_z=0.0, stop=4.0):
        self.row, self.method = row, method
        self.entry, self.exit_z, self.stop = entry, exit_z, stop
        self.pos, self.cooling = 0, False
        self.a, self.b = row["a"], row["b"]

    def zscore(self, pa, pb):
        r = self.row
        if self.method == "coint":
            return (np.log(pa) - r["beta"] * np.log(pb) - r["alpha"] - r["mu"]) / r["sd"]
        return (pa / r["a0"] - pb / r["b0"] - r["d_mu"]) / r["d_sd"]

    def weights(self):
        """Gross exposure of one, split by the hedge ratio (cointegration) or evenly (distance)."""
        if self.method == "coint":
            k = 1 + abs(self.row["beta"])
            return 1 / k, -self.row["beta"] / k
        return 0.5, -0.5

    def step(self, pa, pb):
        """New position for today: +1 long A / short B, -1 the reverse, 0 flat."""
        z = self.zscore(pa, pb) if pa > 0 and pb > 0 else np.nan
        if not np.isfinite(z):
            self.pos = 0
            return self.pos
        if abs(z) < self.entry:
            self.cooling = False                                      # after a stop, wait until the spread calms down
        if (self.pos == -1 and z <= self.exit_z) or (self.pos == 1 and z >= -self.exit_z):
            self.pos = 0
        if self.pos != 0 and abs(z) >= self.stop:
            self.pos, self.cooling = 0, True
        if self.pos == 0 and not self.cooling and self.entry < abs(z) < self.stop:
            self.pos = -1 if z > 0 else 1
        return self.pos
