"""Experiment configuration (values of the reported v6 run: FAST mode, 100-trial searches).

Every number reported in the paper comes from these settings. All choices were fixed before the
2020-2025 test sample was looked at. Set the environment variable VAR_QUICK=1 for a smoke test in
minutes (NOT for results).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"            # adjusted closes downloaded from Yahoo Finance (CSV)
DATA_PROCESSED = ROOT / "data" / "processed"  # daily log returns in percent (CSV)
CACHE = ROOT / "results" / "cache"           # Optuna DB, GARCH / network forecasts (pickles), selected configs
RESULTS = ROOT / "results"

QUICK = os.environ.get("VAR_QUICK", "0") == "1"

# ---- data ---------------------------------------------------------------------------------------------
# ^GSPC = US equities (tuning asset) | GLD = gold | TLT = 20y+ US Treasuries | USO = WTI crude oil.
# ETFs rather than continuous futures: CL=F settled at a negative price on 20 Apr 2020 (log return undefined).
TICKERS = ["^GSPC", "GLD", "TLT", "USO"]
START, END = "2005-01-01", "2026-01-01"
TEST_START = "2020-01-01"                     # before = training / tuning; from here = out-of-sample
ALPHAS = (0.01, 0.05)                         # 99% and 95% VaR (ascending: needed for the non-crossing head)

# ---- GARCH benchmarks ---------------------------------------------------------------------------------
GARCH_SPECS = [("GARCH", "t"), ("GJR", "t"), ("GJR", "skewt"), ("GJR", "fhs")]
GARCH_MEAN = "Constant"
REFIT_EVERY = 10                              # parameters re-estimated every 10 days, variance filtered daily
HS_WINDOW = 250
N_JOBS = 1

# ---- recurrent quantile networks (FAST values used in the reported run) -------------------------------
BATCH_SIZE, EPOCHS, EPOCHS_TUNE, PATIENCE = 64, 50, 25, 6
VAL_FRAC = 0.15                               # last 15% of the history = chronological early-stopping block
N_SEEDS = 2                                   # networks per walk-forward block (ensemble average)
RETRAIN_FREQ = "Y"                            # retrain from scratch every calendar year
FT_FREQ, FT_EPOCHS, FT_WINDOW, FT_LR_MULT = "M", 5, 750, 0.3   # annex only (fine-tuning, not reported)

# ---- Bayesian optimization (pre-2020 data only) -------------------------------------------------------
TUNE_TICKERS = ["^GSPC"]
TUNE_FOLDS = [("2007-12-31", "2009-12-31"),   # GFC
              ("2010-12-31", "2012-12-31"),   # euro-area crisis / US downgrade
              ("2014-12-31", "2016-12-31"),   # China & oil
              ("2017-12-31", "2019-12-31")]   # Q4-2018 sell-off
N_TRIALS = 100                                # trials per search (equal budget for every method)
TPE_STARTUP = 20                              # random warm-up trials of TPE (and pruner start-up)
SEARCH_SEEDS = [123]
SEED_OFFSET = {"GRU_tpe": 0, "GRU_random": 1000, "LSTM_tpe": 2000}   # distinct sampler seeds per method
SEARCH_METHODS = ["GRU_tpe", "GRU_random", "LSTM_tpe"]
TUNE_SEEDS, RE_SEEDS, TOP_K = 1, 2, 3         # 1 seed per trial; top-3 re-evaluated with 2 fresh seeds
ROBUST_LAMBDA = 0.5                           # J = (1 - lambda) * mean_f S_f + lambda * max_f S_f
TUNE_TOL = 0.01                               # parsimony: smallest net within 1% of the best re-evaluated J
USE_PRUNER = True
SESSION_HOURS = None                          # e.g. 11 on free Colab; re-run to resume

# ---- ex-ante model choices ----------------------------------------------------------------------------
REF, PRIMARY, MAIN_DL = "GARCH_t", "GJR_t", "GRU"
DL_MODELS = ["GRU", "LSTM", "GARCH-GRU", "GRU_RS", "GRU_meanobj"]
COMBOS = {"COMB_GJR_t+GRU": ["GJR_t", "GRU"]}

REGIMES = {
    "Full test": (TEST_START, END),
    "2020": ("2020-01-01", "2021-01-01"),
    "2021": ("2021-01-01", "2022-01-01"),
    "2022": ("2022-01-01", "2023-01-01"),
    "2023-2025": ("2023-01-01", END),
}

if QUICK:   # smoke test only
    TICKERS = TICKERS[:1]; TUNE_TICKERS = TICKERS[:1]; SEARCH_SEEDS = [123]
    GARCH_SPECS = [("GJR", "t"), ("GJR", "fhs"), ("GARCH", "t")]
    EPOCHS, EPOCHS_TUNE, N_SEEDS, REFIT_EVERY, FT_EPOCHS = 3, 2, 1, 63, 1
    N_TRIALS, TUNE_SEEDS, RE_SEEDS, TOP_K, TPE_STARTUP = 4, 1, 1, 2, 2
    TUNE_FOLDS = TUNE_FOLDS[-2:]

RUN = "quick" if QUICK else "fast"            # "fast" = file suffix of the reported run
TAG = f"{START[:4]}_{TEST_START}_{RUN}"

for _p in (DATA_RAW, DATA_PROCESSED, CACHE):
    _p.mkdir(parents=True, exist_ok=True)


def exp_dir(name):
    """results/<expXX_name>/ (created on first use)."""
    p = RESULTS / name
    p.mkdir(parents=True, exist_ok=True)
    return p
