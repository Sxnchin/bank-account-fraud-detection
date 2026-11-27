"""
Shared configuration for the Bank Account Fraud (BAF) pipeline.

Every numbered script imports from here so that paths, the random seed and
the column groupings are defined exactly once.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Fix the Python and NumPy RNGs. Model-level seeds are passed explicitly."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"          # processed splits written by 02_preprocess
MODEL_DIR = ROOT / "models"       # fitted models written by 03_models

# Base.csv is not committed (see .gitignore). It is looked up in this order:
#   1. the BAF_DATA environment variable
#   2. ./Base.csv
#   3. ./data/Base.csv
#   4. ./bank-account-fraud-dataset-neurips-2022/Base.csv  (Kaggle zip layout)
_CANDIDATES = [
    ROOT / "Base.csv",
    DATA_DIR / "Base.csv",
    ROOT / "bank-account-fraud-dataset-neurips-2022" / "Base.csv",
]


def raw_data_path() -> Path:
    env = os.environ.get("BAF_DATA")
    if env:
        return Path(env)
    for p in _CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Base.csv not found. Download it from Kaggle "
        "(sgpjesus/bank-account-fraud-dataset-neurips-2022) and place it in the "
        "project root, in data/, or point BAF_DATA at it."
    )


for _d in (FIG_DIR, RESULTS_DIR, DATA_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Column groups
# --------------------------------------------------------------------------
TARGET = "fraud_bool"
TIME_COL = "month"

CATEGORICAL = ["payment_type", "employment_status", "housing_status", "source", "device_os"]

# Columns where -1 is a documented "missing" sentinel (BAF datasheet).
SENTINEL_MINUS_ONE = [
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]
# intended_balcon_amount: any negative value means "missing" (datasheet).
SENTINEL_NEGATIVE = ["intended_balcon_amount"]
SENTINEL_COLS = SENTINEL_MINUS_ONE + SENTINEL_NEGATIVE

# Protected attribute used for the fairness check (as in the BAF paper).
AGE_COL = "customer_age"
AGE_THRESHOLD = 50

# Temporal split (months are 0..7).
TRAIN_MONTHS = [0, 1, 2, 3, 4]   # fit models during tuning
VAL_MONTHS = [5]                 # tune hyper-parameters / pick settings
TEST_MONTHS = [6, 7]             # final, untouched evaluation
# After tuning, final models are refit on months 0-5 (train + val).

# Operating point used throughout (the paper's headline metric).
TARGET_FPR = 0.05
