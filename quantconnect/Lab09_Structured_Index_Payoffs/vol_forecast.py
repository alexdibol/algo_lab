"""Forecast of SPY volatility over the next 21 days: HAR-style features, Ridge and gradient boosting, refit yearly."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

H = 21


def features(o, h, l, c, vix):
    lr = np.log(c).diff()
    l2 = lr ** 2
    logrv = lambda n: .5 * np.log(252 * l2.rolling(n).mean().clip(lower=1e-7))
    return pd.DataFrame({
        "rv5": logrv(5), "rv21": logrv(21), "rv63": logrv(63), "vix": np.log(vix / 100), "vix_chg5": np.log(vix).diff(5),
        "vix_vs_year": np.log(vix / vix.rolling(252).mean()),
        "range21": .5 * np.log(252 * (np.log(h / l) ** 2 / (4 * np.log(2))).rolling(21).mean().clip(lower=1e-7)),
        "down_share": (l2 * (lr < 0)).rolling(21).sum() / l2.rolling(21).sum(),
        "ret5": lr.rolling(5).sum(), "ret21": lr.rolling(21).sum(), "ret126": lr.rolling(126).sum(),
        "drawdown": np.log(c / c.rolling(252, min_periods=60).max())})


def target(c):
    l2 = np.log(c).diff() ** 2
    return .5 * np.log(252 * l2.rolling(H).mean().shift(-H).clip(lower=1e-7))          # log volatility of the NEXT 21 days


class VolForecaster:
    ready = False

    def fit(self, X, y):
        ok = X.notna().all(axis=1) & y.notna()                                          # unfinished targets are missing, so never used
        X, y = X[ok], y[ok]
        if len(X) < 5 * 252:
            return False
        self.shift = float((y - X["vix"]).mean())                                       # VIX runs above realised volatility
        self.ridge = make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 4, 15))).fit(X, y)
        self.tree = HistGradientBoostingRegressor(max_iter=150, learning_rate=.04, max_depth=3, min_samples_leaf=100,
                                                  l2_regularization=5., random_state=7).fit(X, y)
        self.ready = True
        return True

    def predict(self, x, kind="ml"):
        if kind == "vix":
            return float(np.exp(x["vix"].iloc[-1] + self.shift))
        last = x.iloc[[-1]]
        return float(np.exp((self.ridge.predict(last)[0] + self.tree.predict(last)[0]) / 2))


def standard_shocks(c):
    """Past 21-day returns divided by the volatility that prevailed when they began, standardised."""
    lr = np.log(c).diff()
    s = lr.rolling(H).sum() / (lr.rolling(63).std().shift(H) * np.sqrt(H))
    s = s.replace([np.inf, -np.inf], np.nan).dropna().values
    return (s - s.mean()) / s.std()
