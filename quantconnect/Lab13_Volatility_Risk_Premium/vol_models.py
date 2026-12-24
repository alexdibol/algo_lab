"""Forecasts of SPY volatility over the next 21 trading days (annualised). Refit monthly on finished targets only."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

H, ANN = 21, 252


def daily_variance(o, h, l, c):
    """Range-based daily variance (Garman-Klass) plus the overnight gap."""
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    return (gk.clip(lower=0) + np.log(o / c.shift()) ** 2).clip(lower=1e-8)


def har_features(o, h, l, c, vix):
    dv, r = daily_variance(o, h, l, c), np.log(c).diff()
    lv = lambda s: .5 * np.log(ANN * s)
    x = pd.DataFrame({"day": lv(dv), "week": lv(dv.rolling(5).mean()), "month": lv(dv.rolling(21).mean()), "vix": np.log(vix / 100)})
    extra = pd.DataFrame({"quarter": lv(dv.rolling(63).mean()), "ret5": r.rolling(5).sum(), "ret21": r.rolling(21).sum(),
                          "down": (r.clip(upper=0) ** 2).rolling(21).sum() / (r ** 2).rolling(21).sum(), "vix_chg": np.log(vix).diff(5)})
    return x, extra


def realised_target(c):
    r2 = np.log(c).diff() ** 2
    return np.sqrt(ANN * r2.rolling(H).mean().shift(-H).clip(lower=1e-7))


class VolModels:
    ready = False

    def fit(self, o, h, l, c, vix):
        x, extra = har_features(o, h, l, c, vix)
        y = np.log(realised_target(c))
        full = x.join(extra)
        ok = full.replace([np.inf, -np.inf], np.nan).notna().all(axis=1) & y.notna()
        if ok.sum() < 1000:
            return False
        X, Y = np.c_[np.ones(ok.sum()), x[ok].values], y[ok].values
        self.b = np.linalg.lstsq(X, Y, rcond=None)[0]
        self.smear = np.mean(np.exp(2 * (Y - X @ self.b)))                 # turns a log forecast into an unbiased variance
        self.tree = HistGradientBoostingRegressor(max_iter=150, learning_rate=.04, max_depth=3, min_samples_leaf=100,
                                                  l2_regularization=5., random_state=13).fit(full[ok], Y)
        self.smear_t = np.mean(np.exp(2 * (Y - self.tree.predict(full[ok]))))
        self.ready = True
        return True

    def predict(self, o, h, l, c, vix, kind="har_vix"):
        x, extra = har_features(o, h, l, c, vix)
        har = float(np.sqrt(np.exp(2 * (np.r_[1, x.iloc[-1].values] @ self.b)) * self.smear))
        if kind == "har_vix":
            return har
        t = float(np.sqrt(np.exp(2 * self.tree.predict(x.join(extra).iloc[[-1]])[0]) * self.smear_t))
        return t if kind == "boosting" else (har + t) / 2
