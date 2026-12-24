"""Lab 01 - AEGIS. Every number that shapes the strategy lives here (values follow the notebook)."""

UNIVERSE = {            # ticker: asset class
    "SPY": "us_equity", "QQQ": "us_equity", "IWM": "us_equity", "DIA": "us_equity",
    "EFA": "intl_equity", "EEM": "intl_equity", "TLT": "bonds", "IEF": "bonds", "GLD": "gold", "BIL": "cash"}
CREDIT = ["HYG", "LQD"]                     # read for signals, never traded
TICKERS = list(UNIVERSE)
CASH = "BIL"
RISKY = [t for t in TICKERS if t != CASH]
CLASSES = ["us_equity", "intl_equity", "bonds", "gold"]
W_REF = {"SPY": .20, "QQQ": .10, "IWM": .05, "DIA": .05, "EFA": .08, "EEM": .05,
         "TLT": .12, "IEF": .18, "GLD": .10, "BIL": .07}          # Black-Litterman reference portfolio

HISTORY_START = (2007, 6, 1)                # BIL starts trading in mid-2007
HORIZON, EMBARGO = 5, 5                     # forecast horizon and extra purge gap, trading days
MIN_TRAIN_DAYS, DECAY_HALFLIFE = 756, 504
RETRAIN_MONTHS, HMM_REFIT_MONTHS = 2, 3
SEEDS, RIDGE_BLEND = (7, 21, 42), 0.30
HMM_STATES, HMM_MIN_OBS = 3, 504

COV_LOOKBACK, EWMA_LAMBDA, COV_BLEND = 252, 0.94, 0.5
BL_TAU, BL_DELTA, REGIME_GAMMA_MULT = 0.05, 2.5, 2.0
TARGET_VOL = 0.10
REGIME_VOL_SCALE = (1.15, 1.00, 0.60)       # calm / mid / stress
MAX_WEIGHT, MAX_EQUITY = 0.35, 0.80
DD_SOFT, DD_HARD, DD_FLOOR, DD_WINDOW = -0.08, -0.20, 0.40, 126
RISK_SCALE_BOUNDS = (0.40, 1.25)
TC_BPS, TURNOVER_AVERSION, NO_TRADE_BAND = 3.0, 2.0, 0.01
AGENT_VIEW_IC = 0.03
