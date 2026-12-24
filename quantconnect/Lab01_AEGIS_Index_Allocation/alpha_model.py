"""Purged, embargoed walk-forward ensemble: LightGBM (Huber) x 3 seeds plus a Ridge anchor."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from config import *

PARAMS = dict(n_estimators=250, learning_rate=0.03, num_leaves=15, max_depth=5, min_child_samples=150, subsample=0.7,
              subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0, reg_alpha=0.5, objective="huber", alpha=1.5, verbose=-1, n_jobs=1)


class AlphaModel:
    def __init__(self):
        self.trees, self.ridge = [], None
        self.history, self.ic = {}, []                       # past predictions and their realised rank IC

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
        keep = pos <= len(uniq) - 1 - EMBARGO                # labels already ended HORIZON days ago; add the embargo
        d, pos = d[keep], pos[keep]
        self.cols = [c for c in panel.columns]
        x, y = d[self.cols], d["y"].clip(*d["y"].quantile([0.01, 0.99]))
        w = 0.5 ** ((pos.max() - pos) / DECAY_HALFLIFE)
        self.med = x.median()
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
        """Score old forecasts once their five-day outcome is known. Returns the trailing one-year mean."""
        for day in sorted(self.history):
            i = close.index.searchsorted(day)
            if i + HORIZON >= len(close):
                break
            real = np.log(close.iloc[i + HORIZON] / close.iloc[i])[RISKY]
            self.ic.append(self.history.pop(day).rank().corr(real.rank()))
        recent = [v for v in self.ic[-52:] if np.isfinite(v)]
        return float(np.mean(recent)) if len(recent) >= 12 else 0.0
