"""
Reusable preprocessing steps for the BAF pipeline.

Kept separate from 02_preprocess.py (the runner) so that 03_models.py and
04_evaluate.py can import exactly the same transformations.

Design rule: anything that LEARNS from data (category lists, medians, means,
standard deviations) is fitted on training rows only and then applied to
validation / test rows. Nothing here looks at the target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import CATEGORICAL, SENTINEL_MINUS_ONE, SENTINEL_NEGATIVE, TARGET, TIME_COL


# --------------------------------------------------------------------------
# Step 1 - sentinels -> NaN, plus explicit missing-indicator flags
# --------------------------------------------------------------------------
def replace_sentinels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the dataset's documented "missing" codes to NaN and add an
    `<col>_is_missing` 0/1 flag for each affected column.

    Why both? NaN stops -1 being treated as a real (tiny) value, while the
    flag keeps the fact that the value was missing - EDA showed missingness
    itself is predictive (e.g. 4.6x fraud rate when prev_address is missing).
    This is stateless (no fitting), so it is safe to apply to every split.
    """
    out = df.copy()
    for c in SENTINEL_MINUS_ONE:
        miss = out[c] == -1
        out[f"{c}_is_missing"] = miss.astype("uint8")
        out[c] = out[c].astype("float64").mask(miss)
    for c in SENTINEL_NEGATIVE:
        miss = out[c] < 0
        out[f"{c}_is_missing"] = miss.astype("uint8")
        out[c] = out[c].mask(miss)
    return out


# --------------------------------------------------------------------------
# Step 2 - drop columns with no information
# --------------------------------------------------------------------------
def find_uninformative(train: pd.DataFrame, near_constant_share: float = 0.99) -> pd.DataFrame:
    """
    Report constant and near-constant columns, measured on TRAINING rows only.
    Returns a table; the caller decides what to drop (constant -> always drop).
    """
    rows = []
    for c in train.columns:
        if c in (TARGET, TIME_COL):
            continue
        vc = train[c].value_counts(normalize=True, dropna=False)
        top_share = vc.iloc[0]
        if top_share < near_constant_share:
            continue
        minority = train[c] != vc.index[0]
        rows.append({
            "column": c,
            "n_unique": int(train[c].nunique(dropna=False)),
            "top_value": vc.index[0],
            "top_share": top_share,
            "minority_rows": int(minority.sum()),
            "fraud_rate_minority": train.loc[minority, TARGET].mean() if minority.any() else np.nan,
            "fraud_rate_majority": train.loc[~minority, TARGET].mean(),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Step 3 - one-hot encode categoricals (fit on train)
# --------------------------------------------------------------------------
def fit_one_hot(train: pd.DataFrame) -> OneHotEncoder:
    """
    Learn the category levels from training rows.

    - handle_unknown="ignore": a level never seen in training becomes all-zeros
      instead of crashing (none occur in BAF, but it is the safe default).
    - No level is dropped (drop=None). Both models are regularised, so the
      redundant column causes no numerical problem, and keeping every level
      makes LR coefficients and LightGBM importances easier to read.
    """
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.uint8)
    enc.fit(train[CATEGORICAL])
    return enc


def apply_one_hot(df: pd.DataFrame, enc: OneHotEncoder) -> pd.DataFrame:
    dummies = pd.DataFrame(enc.transform(df[CATEGORICAL]),
                           columns=enc.get_feature_names_out(CATEGORICAL),
                           index=df.index)
    return pd.concat([df.drop(columns=CATEGORICAL), dummies], axis=1)


# --------------------------------------------------------------------------
# Step 4 - logistic-regression-only transform (impute + scale)
# --------------------------------------------------------------------------
def make_lr_preprocessor(feature_cols: list[str]) -> Pipeline:
    """
    Median imputation followed by standardisation, for logistic regression ONLY.

    - LR cannot take NaN, so missing values are filled with the TRAINING median.
      The `_is_missing` flags already tell the model which values were filled.
    - LR is fitted by gradient-based optimisation with an L2 penalty; both work
      badly when features are on wildly different scales (income in [0.1, 0.9]
      vs. zip_count_4w in the thousands). StandardScaler fixes that and makes
      coefficients comparable ("effect of +1 standard deviation").
    - All columns (including 0/1 flags and dummies) are scaled so every
      coefficient is on the same per-SD scale.
    - LightGBM does NOT get this: trees are invariant to monotone rescaling and
      handle NaN natively (they learn which branch missing values go to).

    Returned unfitted; it is fitted inside a model pipeline on training rows only.
    """
    return Pipeline([
        ("select", ColumnTransformer([("keep", "passthrough", feature_cols)],
                                     verbose_feature_names_out=False)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
