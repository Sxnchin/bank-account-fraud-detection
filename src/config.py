"""Paths, seed, column groups and the month-based split used by every script."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

for _d in (FIG_DIR, RESULTS_DIR, DATA_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def raw_data_path() -> Path:
    """Find Base.csv: $BAF_DATA, the project root, data/, or the unzipped Kaggle folder."""
    if os.environ.get("BAF_DATA"):
        return Path(os.environ["BAF_DATA"])
    for p in (ROOT / "Base.csv", DATA_DIR / "Base.csv",
              ROOT / "bank-account-fraud-dataset-neurips-2022" / "Base.csv"):
        if p.exists():
            return p
    raise FileNotFoundError("Base.csv not found (see README for where to put it).")


TARGET = "fraud_bool"
TIME_COL = "month"
CATEGORICAL = ["payment_type", "employment_status", "housing_status", "source", "device_os"]

# Per the BAF datasheet, -1 means "missing" in these columns, and any negative
# value means missing for intended_balcon_amount.
SENTINEL_MINUS_ONE = [
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]
SENTINEL_NEGATIVE = ["intended_balcon_amount"]
SENTINEL_COLS = SENTINEL_MINUS_ONE + SENTINEL_NEGATIVE

AGE_COL = "customer_age"
AGE_THRESHOLD = 50

# Tune on months 0-4 vs month 5, then refit on 0-5 and test once on 6-7.
TRAIN_MONTHS = [0, 1, 2, 3, 4]
VAL_MONTHS = [5]
TEST_MONTHS = [6, 7]

TARGET_FPR = 0.05
