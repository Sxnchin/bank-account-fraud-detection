"""Preprocessing steps shared by 02_preprocess, 03_models and 04_evaluate.

Anything learned from data (category levels, medians, scaling) is fit on
training months only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import CATEGORICAL, SENTINEL_MINUS_ONE, SENTINEL_NEGATIVE, TARGET, TIME_COL


def replace_sentinels(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the missing-value codes into NaN and add a <col>_is_missing flag.

    The flag matters: in the EDA, fraud is several times more common when some
    of these fields are missing, so missingness is a signal in itself.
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


def find_uninformative(train: pd.DataFrame, near_constant_share: float = 0.99) -> pd.DataFrame:
    """List columns where one value covers >= near_constant_share of training rows,
    with the fraud rate for the rare vs common value."""
    rows = []
    for c in train.columns:
        if c in (TARGET, TIME_COL):
            continue
        vc = train[c].value_counts(normalize=True, dropna=False)
        if vc.iloc[0] < near_constant_share:
            continue
        minority = train[c] != vc.index[0]
        rows.append({
            "column": c,
            "n_unique": int(train[c].nunique(dropna=False)),
            "top_value": vc.index[0],
            "top_share": vc.iloc[0],
            "minority_rows": int(minority.sum()),
            "fraud_rate_minority": train.loc[minority, TARGET].mean() if minority.any() else np.nan,
            "fraud_rate_majority": train.loc[~minority, TARGET].mean(),
        })
    return pd.DataFrame(rows)


def fit_one_hot(train: pd.DataFrame) -> OneHotEncoder:
    # Keep every level (no drop="first"): both models are regularised, and it
    # makes coefficients and importances easier to read.
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.uint8)
    enc.fit(train[CATEGORICAL])
    return enc


def apply_one_hot(df: pd.DataFrame, enc: OneHotEncoder) -> pd.DataFrame:
    dummies = pd.DataFrame(enc.transform(df[CATEGORICAL]),
                           columns=enc.get_feature_names_out(CATEGORICAL),
                           index=df.index)
    return pd.concat([df.drop(columns=CATEGORICAL), dummies], axis=1)


def make_lr_preprocessor(feature_cols: list[str]) -> Pipeline:
    """Median imputation + standard scaling, used for logistic regression only.

    Every column is scaled (flags included) so the coefficients are all
    "change in log-odds per standard deviation". The tree models skip this:
    they handle NaN natively and don't care about scale.
    """
    return Pipeline([
        ("select", ColumnTransformer([("keep", "passthrough", feature_cols)],
                                     verbose_feature_names_out=False)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
