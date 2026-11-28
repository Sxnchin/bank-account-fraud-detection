"""Clean the raw data, split it by month and save model-ready parquet files.

Train = months 0-4, validation = month 5, test = months 6-7. Also checks for
leakage and measures how much each feature drifts between train and test.

Writes data/{train,val,test}.parquet, data/features.json,
results/preprocessing_*.csv and figures/prep_feature_drift_psi.png.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact

from config import (
    CATEGORICAL, DATA_DIR, RESULTS_DIR, SENTINEL_COLS, TARGET, TEST_MONTHS, TIME_COL,
    TRAIN_MONTHS, VAL_MONTHS, raw_data_path, set_seed,
)
from preprocessing import (
    apply_one_hot, find_uninformative, fit_one_hot, make_lr_preprocessor, replace_sentinels,
)
from plot_style import NEUTRAL, SERIES, SURFACE, TEXT_2, apply_style, save

set_seed()
apply_style()


def header(title: str) -> None:
    print(f"\n== {title} ==")


# --- Missing values -------------------------------------------------------
header("Sentinels -> NaN")
raw = pd.read_csv(raw_data_path())
df = replace_sentinels(raw)
print(df[SENTINEL_COLS].isna().sum().rename("n_nan").to_string())
print(f"Rows missing at least one of these: {df[SENTINEL_COLS].isna().any(axis=1).mean():.1%} "
      "(too many to drop rows)")

# --- Split by month -------------------------------------------------------
# The fraud rate and several features drift month to month, so a random split
# would leak the future into training. Same protocol as the BAF paper.
header("Split")
split_of_month = {**{m: "train" for m in TRAIN_MONTHS},
                  **{m: "val" for m in VAL_MONTHS},
                  **{m: "test" for m in TEST_MONTHS}}
df["split"] = df[TIME_COL].map(split_of_month)
assert df["split"].notna().all()
for name in ["train", "val", "test"]:
    print(f"{name:<5} months {sorted(m for m, s in split_of_month.items() if s == name)}")

fit_rows = df["split"].isin(["train", "val"])  # everything learned comes from months 0-5
fit_df = df.loc[fit_rows]

# --- Near-constant columns ------------------------------------------------
# Drop a column if it's constant, or if >= 99% of rows share one value and the
# rare value's fraud rate isn't significantly different (Fisher exact, p > 0.05).
header("Near-constant columns (months 0-5)")
cand = find_uninformative(fit_df.drop(columns=["split"]))


def fisher_p(row) -> float:
    minority = fit_df[row.column] != row.top_value
    if not minority.any():
        return np.nan
    y = fit_df[TARGET]
    table = [[int((minority & (y == 1)).sum()), int((minority & (y == 0)).sum())],
             [int((~minority & (y == 1)).sum()), int((~minority & (y == 0)).sum())]]
    return fisher_exact(table)[1]


cand["fisher_p_value"] = cand.apply(fisher_p, axis=1)
cand["decision"] = np.where(
    cand["n_unique"] == 1, "drop (constant)",
    np.where(cand["fisher_p_value"] > 0.05, "drop (near-constant, no fraud signal)",
             "keep (near-constant but informative)"))
cand.to_csv(RESULTS_DIR / "preprocessing_near_constant.csv", index=False)
with pd.option_context("display.width", 200, "display.float_format", "{:,.4f}".format):
    print(cand.to_string(index=False))
DROP = cand.loc[cand["decision"].str.startswith("drop"), "column"].tolist()
print(f"Dropping: {DROP}")
df = df.drop(columns=DROP)

# --- One-hot encoding -----------------------------------------------------
header("One-hot encoding")
enc = fit_one_hot(df.loc[fit_rows])
for c, levels in zip(CATEGORICAL, enc.categories_):
    unseen = sorted(set(df.loc[df.split == "test", c].unique()) - set(levels))
    print(f"{c:<18} {list(levels)}" + (f"  unseen in test: {unseen}" if unseen else ""))
df = apply_one_hot(df, enc)
ONEHOT = list(enc.get_feature_names_out(CATEGORICAL))

# --- Feature set and saved splits -----------------------------------------
# month isn't used as a feature: the test months never appear in training.
header("Features and splits")
FEATURES = [c for c in df.columns if c not in (TARGET, TIME_COL, "split")]
FLAGS = [c for c in FEATURES if c.endswith("_is_missing")]
BINARY = [c for c in FEATURES if c not in FLAGS + ONEHOT and df[c].nunique(dropna=True) == 2]
NUMERIC = [c for c in FEATURES if c not in FLAGS + ONEHOT + BINARY]

df[NUMERIC] = df[NUMERIC].astype("float32")
df[FLAGS + ONEHOT + BINARY] = df[FLAGS + ONEHOT + BINARY].astype("uint8")
df[TARGET] = df[TARGET].astype("uint8")
df[TIME_COL] = df[TIME_COL].astype("uint8")

feature_tbl = pd.DataFrame(
    [(c, "numeric") for c in NUMERIC] + [(c, "binary") for c in BINARY]
    + [(c, "missing_flag") for c in FLAGS] + [(c, "one_hot") for c in ONEHOT],
    columns=["feature", "type"])
feature_tbl.to_csv(RESULTS_DIR / "preprocessing_feature_list.csv", index=False)
(DATA_DIR / "features.json").write_text(json.dumps(
    {"features": FEATURES, "numeric": NUMERIC, "binary": BINARY,
     "missing_flags": FLAGS, "one_hot": ONEHOT, "dropped": DROP}, indent=2))
print(f"{len(FEATURES)} features: {len(NUMERIC)} numeric, {len(BINARY)} binary, "
      f"{len(FLAGS)} missing flags, {len(ONEHOT)} one-hot")

split_rows = []
for name in ["train", "val", "test"]:
    part = df.loc[df.split == name, FEATURES + [TARGET, TIME_COL]].reset_index(drop=True)
    part.to_parquet(DATA_DIR / f"{name}.parquet", index=False)
    split_rows.append({
        "split": name,
        "months": ",".join(map(str, sorted(part[TIME_COL].unique()))),
        "rows": len(part),
        "frauds": int(part[TARGET].sum()),
        "fraud_rate": part[TARGET].mean(),
    })
split_tbl = pd.DataFrame(split_rows)
split_tbl.to_csv(RESULTS_DIR / "preprocessing_split_summary.csv", index=False)
print(split_tbl.to_string(index=False, float_format="{:.4%}".format))

# --- Sanity checks --------------------------------------------------------
header("Checks")
months = {n: set(df.loc[df.split == n, TIME_COL]) for n in ["train", "val", "test"]}
checks = {
    "splits cover every row": split_tbl.rows.sum() == len(raw),
    "splits share no months": not (months["train"] & months["val"]
                                   or months["train"] & months["test"]
                                   or months["val"] & months["test"]),
    "training months all precede test months": max(months["train"] | months["val"]) < min(months["test"]),
    "no -1 sentinels left": not (df[[c for c in SENTINEL_COLS if c in df]] == -1).any().any(),
    "NaN only in sentinel columns": set(df[FEATURES].columns[df[FEATURES].isna().any()]) <= set(SENTINEL_COLS),
    "one level set per categorical": all(
        (df[[c for c in ONEHOT if c.startswith(f"{cat}_")]].sum(axis=1) == 1).all() for cat in CATEGORICAL),
    "target and month not in features": TARGET not in FEATURES and TIME_COL not in FEATURES,
}
for name, ok in checks.items():
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
assert all(checks.values())

# The LR scaler is fit on train only, so train comes out at exactly mean 0 / SD 1
# and validation only approximately.
train_X = df.loc[df.split == "train", FEATURES]
val_X = df.loc[df.split == "val", FEATURES]
lr_prep = make_lr_preprocessor(FEATURES).fit(train_X)
zt, zv = lr_prep.transform(train_X), lr_prep.transform(val_X)
scaler_check = pd.DataFrame({
    "set": ["train (fit here)", "validation (transform only)"],
    "max_abs_column_mean": [np.abs(zt.mean(0)).max(), np.abs(zv.mean(0)).max()],
    "min_column_std": [zt.std(0).min(), zv.std(0).min()],
    "max_column_std": [zt.std(0).max(), zv.std(0).max()],
    "any_nan_after": [np.isnan(zt).any(), np.isnan(zv).any()],
})
scaler_check.to_csv(RESULTS_DIR / "preprocessing_scaler_check.csv", index=False)
print(scaler_check.to_string(index=False, float_format="{:.4f}".format))

# --- Drift between training and test months -------------------------------
# Population Stability Index per feature (features only, no labels).
# Usual reading: < 0.10 stable, 0.10-0.25 moderate, > 0.25 major shift.
header("Drift (PSI, months 0-5 vs 6-7)")


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    e_nan, a_nan = expected.isna().mean(), actual.isna().mean()
    e, a = expected.dropna(), actual.dropna()
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) <= 2:  # binary or near-constant: compare the values directly
        cats = np.union1d(e.unique(), a.unique())
        e_p = e.value_counts(normalize=True).reindex(cats, fill_value=0).values * (1 - e_nan)
        a_p = a.value_counts(normalize=True).reindex(cats, fill_value=0).values * (1 - a_nan)
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        e_p = np.histogram(e, edges)[0] / len(expected)
        a_p = np.histogram(a, edges)[0] / len(actual)
    e_p, a_p = np.append(e_p, e_nan), np.append(a_p, a_nan)  # missing gets its own bin
    e_p, a_p = np.clip(e_p, 1e-6, None), np.clip(a_p, 1e-6, None)
    return float(np.sum((a_p - e_p) * np.log(a_p / e_p)))


drift = pd.DataFrame({
    "feature": NUMERIC + BINARY,
    "psi": [psi(df.loc[fit_rows, c], df.loc[df.split == "test", c]) for c in NUMERIC + BINARY],
}).sort_values("psi", ascending=False)
drift["level"] = pd.cut(drift["psi"], [-np.inf, 0.10, 0.25, np.inf],
                        labels=["stable", "moderate", "major"])
drift.to_csv(RESULTS_DIR / "preprocessing_drift_psi.csv", index=False)
print(drift.to_string(index=False, float_format="{:.4f}".format))

fig, ax = plt.subplots(figsize=(8, 6.5))
d = drift.iloc[::-1]
colors = [SERIES[6] if p > 0.25 else SERIES[0] if p > 0.10 else NEUTRAL for p in d["psi"]]
ax.barh(d["feature"], d["psi"], color=colors, height=0.65)
for p, v in enumerate(d["psi"]):
    if v > 0.10:
        ax.text(v + 0.03, p, f"{v:.2f}", va="center", fontsize=8, color=TEXT_2,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))
ax.axvline(0.10, color=TEXT_2, ls=":", lw=1.2, label="0.10: moderate shift")
ax.axvline(0.25, color=TEXT_2, ls="--", lw=1.2, label="0.25: major shift")
ax.barh([np.nan], [np.nan], color=SERIES[6], label="major (> 0.25)")
ax.barh([np.nan], [np.nan], color=SERIES[0], label="moderate (0.10-0.25)")
ax.barh([np.nan], [np.nan], color=NEUTRAL, label="stable (< 0.10)")
ax.legend(loc="lower right")
ax.set_xlim(0, d["psi"].max() * 1.12)
ax.set_xlabel("Population Stability Index (train months 0-5 vs test months 6-7)")
ax.set_title("Feature drift between training and test months")
ax.tick_params(axis="y", labelsize=8)
ax.grid(axis="y", visible=False)
save(fig, "prep_feature_drift_psi")
