"""Two learners from the notebook that need no text: event cells with shrinkage, and shallow gradient boosting."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

NUM = ["move", "shock", "vol", "mom20", "mom5", "next1", "avol", "ladv"]


def catalyst(row_avol, days_since_filing):
    """Stand-in for the headline: did the move come with a stated reason?"""
    if 0 <= days_since_filing <= 5:
        return "company report"
    return "heavy volume" if row_avol > np.log(3) else "no visible reason"


class DriftModel:
    ready = False

    def fit(self, ev, use_cells):
        """ev: finished events with their outcome z (drift / expected volatility)."""
        self.use_cells = use_cells
        z = ev["z"].clip(-3, 3)
        self.tree = HistGradientBoostingRegressor(max_iter=120, learning_rate=.03, max_leaf_nodes=8, min_samples_leaf=100,
                                                  l2_regularization=10, early_stopping=False, random_state=0).fit(ev[NUM], z)
        self.sd_tree = np.std(self.tree.predict(ev[NUM])) + 1e-9
        # empirical Bayes: noisy cells are pulled towards the average of their direction
        d = ev.assign(z=z, up=ev["move"] > 0)
        self.base = d.groupby("up")["z"].mean().to_dict()
        g = d.groupby(["cat", "up"])["z"].agg(["mean", "var", "size"])
        prior = np.array([self.base[u] for _, u in g.index])
        se2 = (g["var"] / g["size"]).fillna(1).values
        tau2 = max(np.average((g["mean"].values - prior) ** 2 - se2, weights=g["size"].values), 1e-4)
        self.cells = dict(zip(g.index, prior + tau2 / (tau2 + se2) * (g["mean"].values - prior)))
        self.sd_cell = np.std([self.cells[c, u] for c, u in zip(d["cat"], d["up"])]) + 1e-9
        self.ready = True

    def predict(self, ev):
        s = self.tree.predict(ev[NUM]) / self.sd_tree
        if self.use_cells:
            c = np.array([self.cells.get((k, m > 0), self.base.get(m > 0, 0.0)) for k, m in zip(ev["cat"], ev["move"])]) / self.sd_cell
            s = (s + c) / 2
        return pd.Series(np.clip(s, -2, 2), ev.index)
