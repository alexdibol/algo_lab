"""Eighty-odd stationary features from open, high, low, close and volume, plus the seven-indicator trend vote."""
import numpy as np
import pandas as pd
from indicators import *


def build_features(data):
    o, h, l, c, v = (data[k] for k in ("open", "high", "low", "close", "volume"))
    lp = np.log(c)
    lr = lp.diff()
    f = {}
    for n in (1, 5, 10, 21, 63, 126, 252):
        f[f"ret_{n}"] = lp - lp.shift(n)
    vol20 = lr.rolling(20).std()
    for n in (5, 21, 63):
        f[f"mom_z_{n}"] = f[f"ret_{n}"] / (vol20 * np.sqrt(n))
    f["ret_252_ex21"] = f["ret_252"] - f["ret_21"]
    # trend
    a14 = atr(h, l, c, 14)
    for n in (10, 20, 50, 100, 200):
        f[f"dist_ema_{n}"] = (c - ema(c, n)) / a14
    f["ema_10_50"] = ema(c, 10) / ema(c, 50) - 1
    f["ema_50_200"] = ema(c, 50) / ema(c, 200) - 1
    line, _, hist = macd(c)
    f["macd_n"], f["macd_hist_n"] = line / c, hist / c
    f["macd_hist_slope"] = f["macd_hist_n"].diff(3)
    dx, pdi, mdi = adx(h, l, c)
    f["adx"], f["di_spread"] = dx, pdi - mdi
    up, dn = aroon(h, l)
    f["aroon_osc"] = up - dn
    ten, kij, sa, sb = ichimoku(h, l)
    top, bot = np.maximum(sa, sb), np.minimum(sa, sb)
    f["ichi_tk"] = (ten - kij) / c
    f["ichi_cloud_pos"] = pd.Series(np.where(c > top, (c - top) / c, np.where(c < bot, (c - bot) / c, 0.0)), c.index).where(top.notna())
    f["ichi_cloud_thick"] = (sa - sb) / c
    st_dir, st_line = supertrend(h, l, c)
    f["supertrend_dir"], f["supertrend_dist"] = st_dir, (c - st_line) / c
    k_line, er = kama(c)
    f["kama_dist"], f["eff_ratio"] = c / k_line - 1, er
    for n in (20, 63):
        slope, r2 = rolling_trend_stats(lp, n)
        f[f"lin_slope_{n}"], f[f"lin_r2_{n}"] = slope * 252, r2
    # oscillators
    for n in (2, 14, 28):
        f[f"rsi_{n}"] = rsi(c, n)
    k, d = stochastic(h, l, c)
    f["stoch_k"], f["stoch_kd"] = k, k - d
    f["willr"], f["cci"], f["tsi"], f["mfi"] = williams_r(h, l, c), cci(h, l, c), tsi(c), mfi(h, l, c, v)
    f["rsi_x_adx"] = (f["rsi_14"] - 50) * dx / 100
    # volatility and channels
    f["atr_pct"], f["atr_ratio_5_50"] = a14 / c, atr(h, l, c, 5) / atr(h, l, c, 50)
    bm, bu, bl = bollinger(c)
    _, ku, kl = keltner(h, l, c)
    f["bb_pctb"], f["bb_width"] = (c - bl) / (bu - bl), (bu - bl) / bm
    f["bb_width_z"] = zscore(f["bb_width"], 126)
    f["squeeze"] = ((bu < ku) & (bl > kl)).astype(float)
    for n in (20, 55):
        dh, dl = donchian(h, l, n)
        f[f"donch_pos_{n}"] = (c - dl) / (dh - dl).replace(0, np.nan)
    f["vol_park_20"], f["vol_gk_20"] = parkinson_vol(h, l, 20), garman_klass_vol(o, h, l, c, 20)
    f["vol_yz_20"], f["vol_yz_60"] = yang_zhang_vol(o, h, l, c, 20), yang_zhang_vol(o, h, l, c, 60)
    f["vol_ratio"] = f["vol_yz_20"] / f["vol_yz_60"]
    f["vol_of_vol"] = f["vol_yz_20"].rolling(63).std() / f["vol_yz_20"].rolling(63).mean()
    f["ulcer"], f["drawdown_252"] = ulcer_index(c), c / c.rolling(252).max() - 1
    # distribution shape and memory
    f["skew_63"], f["kurt_63"] = lr.rolling(63).skew(), lr.rolling(63).kurt()
    f["autocorr_63"], f["hurst_100"] = lr.rolling(63).corr(lr.shift(1)), rolling_hurst(lp, 100)
    # volume
    ob = obv(c, v)
    f["obv_slope"] = (ob - ob.shift(21)) / v.rolling(21).sum()
    f["cmf"], f["vol_z"] = cmf(h, l, c, v), zscore(np.log(v), 63)
    f["pv_corr"] = lr.rolling(21).corr(np.log(v).diff())
    tp = (h + l + c) / 3
    f["vwap_dist_20"] = c / ((tp * v).rolling(20).sum() / v.rolling(20).sum()) - 1
    # candles
    rng = (h - l).replace(0, np.nan)
    f["body"] = (c - o) / rng
    f["upper_wick"], f["lower_wick"] = (h - np.maximum(o, c)) / rng, (np.minimum(o, c) - l) / rng
    f["gap"], f["range_z"] = np.log(o / c.shift()), zscore(np.log(h / l), 63)
    f["ffd_z"] = zscore(fracdiff_ffd(lp), 252)
    # weekly indicators, only from weeks that are over
    w = data.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    wc = w["close"]
    wf = pd.DataFrame({"w_rsi": rsi(wc), "w_macd_hist": macd(wc)[2] / wc, "w_trend": wc / ema(wc, 26) - 1,
                       "w_adx": adx(w["high"], w["low"], wc)[0], "w_ret_13": np.log(wc).diff(13)})
    wf = wf[wf.index <= data.index[-1]].reindex(c.index, method="ffill")
    out = pd.concat([pd.DataFrame(f), wf], axis=1)
    return out.replace([np.inf, -np.inf], np.nan)


def trend_vote(f):
    """Primary model: seven classic trend indicators vote; the sign is the side of the trade."""
    cols = ["ema_10_50", "supertrend_dir", "macd_hist_n", "ichi_cloud_pos", "di_spread", "ret_126", "kama_dist"]
    return np.sign(f[cols]).fillna(0).sum(axis=1)
