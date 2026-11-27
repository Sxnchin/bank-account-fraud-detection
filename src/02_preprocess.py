"""
02_preprocess.py - Turn the raw BAF Base CSV into model-ready, time-split data.

Steps (each is explained where it happens and in results/preprocessing_summary.md)
  1. Sentinel values -> NaN, plus <col>_is_missing flags
  2. Temporal split: train = months 0-4, validation = month 5, test = months 6-7
  3. Drop constant / uninformative near-constant columns (decided on months 0-5)
  4. One-hot encode categoricals (levels learned from months 0-5)
  5. Save the splits to data/*.parquet
  6. Sanity / leakage checks, and a check that the LR scaler is fit on train only
  7. Feature drift between training and test months (PSI; no labels used)

Outputs
  data/{train,val,test}.parquet       processed splits (gitignored)
  results/preprocessing_*.csv         split sizes, feature list, dropped columns, drift
  results/preprocessing_summary.md    written record of every decision
  figures/prep_feature_drift_psi.png

Run:  python src/02_preprocess.py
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


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ==========================================================================
# 1. Load and replace sentinels
# ==========================================================================
section("1. Load and replace sentinel values with NaN (+ is_missing flags)")
raw = pd.read_csv(raw_data_path())
print(f"Raw data: {raw.shape[0]:,} rows x {raw.shape[1]} columns")

df = replace_sentinels(raw)
flag_cols = [f"{c}_is_missing" for c in SENTINEL_COLS]
print(f"Added {len(flag_cols)} flag columns; NaNs now present in:")
print(df[SENTINEL_COLS].isna().sum().rename("n_nan").to_string())
any_missing_share = df[SENTINEL_COLS].isna().any(axis=1).mean()
print(f"Rows missing at least one of these fields: {any_missing_share:.1%}")

# ==========================================================================
# 2. Temporal split (no shuffling)
# ==========================================================================
section("2. Temporal split")
# Fraud patterns drift over time (EDA: fraud rate 0.87% -> 1.47%). A random
# split would let the model train on rows from the same months it is tested
# on, overstating performance. Training on the past and testing on the future
# mirrors deployment and matches the BAF paper's protocol.
split_of_month = {**{m: "train" for m in TRAIN_MONTHS},
                  **{m: "val" for m in VAL_MONTHS},
                  **{m: "test" for m in TEST_MONTHS}}
df["split"] = df[TIME_COL].map(split_of_month)
assert df["split"].notna().all(), "every month must belong to exactly one split"
for name in ["train", "val", "test"]:
    print(f"  {name:<5} <- months {sorted(m for m, s in split_of_month.items() if s == name)}")

fit_rows = df["split"].isin(["train", "val"])   # months 0-5: the only rows used to learn anything
fit_df = df.loc[fit_rows]

# ==========================================================================
# 3. Constant / near-constant columns (decided on months 0-5 only)
# ==========================================================================
section("3. Constant and near-constant columns (months 0-5 only)")
cand = find_uninformative(fit_df.drop(columns=["split"]))


def fisher_p(row) -> float:
    """Does the rare value have a different fraud rate from the common one?"""
    col = fit_df[row.column]
    minority = col != row.top_value
    if not minority.any():
        return np.nan
    y = fit_df[TARGET]
    table = [[int((minority & (y == 1)).sum()), int((minority & (y == 0)).sum())],
             [int((~minority & (y == 1)).sum()), int((~minority & (y == 0)).sum())]]
    return fisher_exact(table)[1]


cand["fisher_p_value"] = cand.apply(fisher_p, axis=1)
# Rule: drop if constant (one value), or if near-constant (>= 99% one value)
# AND the rare value's fraud rate is not significantly different (p > 0.05).
# Near-constant columns whose rare value IS informative are kept: they cost one
# column and both models are regularised.
cand["decision"] = np.where(
    cand["n_unique"] == 1, "drop (constant)",
    np.where(cand["fisher_p_value"] > 0.05, "drop (near-constant, no fraud signal)",
             "keep (near-constant but informative)"))
cand.to_csv(RESULTS_DIR / "preprocessing_near_constant.csv", index=False)
with pd.option_context("display.width", 200, "display.float_format", "{:,.4f}".format):
    print(cand.to_string(index=False))
DROP = cand.loc[cand["decision"].str.startswith("drop"), "column"].tolist()
print(f"\nDropping: {DROP}")
df = df.drop(columns=DROP)

# ==========================================================================
# 4. One-hot encoding (levels learned on months 0-5)
# ==========================================================================
section("4. One-hot encode categoricals")
enc = fit_one_hot(df.loc[fit_rows])
for c, levels in zip(CATEGORICAL, enc.categories_):
    unseen = sorted(set(df.loc[df.split == "test", c].unique()) - set(levels))
    print(f"  {c:<18} {len(levels)} levels {list(levels)}"
          + (f"  UNSEEN in test: {unseen}" if unseen else ""))
df = apply_one_hot(df, enc)
ONEHOT = list(enc.get_feature_names_out(CATEGORICAL))

# ==========================================================================
# 5. Final feature set, dtypes, save
# ==========================================================================
section("5. Final feature set and saved splits")
# `month` is NOT a feature: it defines the split, the test months (6, 7) never
# appear in training, and the velocity features already carry its effect
# (r = -0.85 between month and velocity_4w in EDA).
NON_FEATURES = [TARGET, TIME_COL, "split"]
FEATURES = [c for c in df.columns if c not in NON_FEATURES]
FLAGS = [c for c in FEATURES if c.endswith("_is_missing")]
BINARY = [c for c in FEATURES if c not in FLAGS + ONEHOT and df[c].nunique(dropna=True) == 2]
NUMERIC = [c for c in FEATURES if c not in FLAGS + ONEHOT + BINARY]

# Compact dtypes: float32 for numerics (NaN allowed), uint8 for 0/1 columns.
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
print(f"{len(FEATURES)} features = {len(NUMERIC)} numeric + {len(BINARY)} binary + "
      f"{len(FLAGS)} missing flags + {len(ONEHOT)} one-hot")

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
print("Final models are refit on train + val (months 0-5) before testing on months 6-7.")

# ==========================================================================
# 6. Sanity and leakage checks
# ==========================================================================
section("6. Sanity and leakage checks")
months = {n: set(df.loc[df.split == n, TIME_COL]) for n in ["train", "val", "test"]}
checks = {
    "splits cover all 1M rows": split_tbl.rows.sum() == len(raw),
    "train/val/test months are disjoint": not (months["train"] & months["val"]
                                               or months["train"] & months["test"]
                                               or months["val"] & months["test"]),
    "all training months precede all test months": max(months["train"] | months["val"]) < min(months["test"]),
    "no leftover sentinel -1 values": not (df[[c for c in SENTINEL_COLS if c in df]] == -1).any().any(),
    "NaN only in sentinel columns": set(df[FEATURES].columns[df[FEATURES].isna().any()]) <= set(SENTINEL_COLS),
    "one-hot rows sum to 1 per categorical": all(
        (df[[c for c in ONEHOT if c.startswith(f"{cat}_")]].sum(axis=1) == 1).all() for cat in CATEGORICAL),
    "target and month are not features": TARGET not in FEATURES and TIME_COL not in FEATURES,
}
for name, ok in checks.items():
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
assert all(checks.values()), "a sanity check failed - see above"

# LR preprocessor: fitted on training rows only, then applied to validation.
# Train columns should be exactly mean 0 / std 1; validation only approximately.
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
print("\nLR imputer + scaler fitted on train only:")
print(scaler_check.to_string(index=False, float_format="{:.4f}".format))

# ==========================================================================
# 7. Feature drift between training (0-5) and test (6-7) months
# ==========================================================================
section("7. Feature drift: Population Stability Index (train months vs test months)")
# PSI compares the distribution of a feature in two samples. It uses no labels,
# so looking at test-month features here does not leak target information.
# Rule of thumb: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 major shift.


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """PSI with decile bins taken from the expected (training) sample; NaN is its own bin."""
    e_nan, a_nan = expected.isna().mean(), actual.isna().mean()
    e, a = expected.dropna(), actual.dropna()
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) <= 2:                       # (nearly) discrete -> use the values themselves
        cats = np.union1d(e.unique(), a.unique())
        e_p = e.value_counts(normalize=True).reindex(cats, fill_value=0).values * (1 - e_nan)
        a_p = a.value_counts(normalize=True).reindex(cats, fill_value=0).values * (1 - a_nan)
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        e_p = np.histogram(e, edges)[0] / len(expected)
        a_p = np.histogram(a, edges)[0] / len(actual)
    e_p, a_p = np.append(e_p, e_nan), np.append(a_p, a_nan)
    eps = 1e-6
    e_p, a_p = np.clip(e_p, eps, None), np.clip(a_p, eps, None)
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
# Bars above the "major" threshold are highlighted; the rest stay neutral.
colors = [SERIES[6] if p > 0.25 else SERIES[0] if p > 0.10 else NEUTRAL for p in d["psi"]]
ax.barh(d["feature"], d["psi"], color=colors, height=0.65)
for p, (feat, v) in enumerate(zip(d["feature"], d["psi"])):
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

# ==========================================================================
# 8. Written record of decisions
# ==========================================================================
section("8. Summary")
tr, va, te = split_tbl.set_index("split").loc[["train", "val", "test"]].itertuples()
major = drift.loc[drift.level == "major", "feature"].tolist()
moderate = drift.loc[drift.level == "moderate", "feature"].tolist()
kept_nc = cand.loc[cand.decision.str.startswith("keep"), "column"].tolist()

lines = [
    "# Preprocessing summary",
    "",
    "| Split | Months | Rows | Frauds | Fraud rate | Used for |",
    "|---|---|---:|---:|---:|---|",
    f"| train | {tr.months} | {tr.rows:,} | {tr.frauds:,} | {tr.fraud_rate:.2%} | fitting during tuning |",
    f"| validation | {va.months} | {va.rows:,} | {va.frauds:,} | {va.fraud_rate:.2%} | choosing hyper-parameters |",
    f"| test | {te.months} | {te.rows:,} | {te.frauds:,} | {te.fraud_rate:.2%} | final evaluation only (touched once) |",
    "",
    "After tuning, each final model is refit on train + validation (months 0-5) and scored once on the test months.",
    "",
    "## Decisions and why",
    "",
    "1. **Sentinels -> NaN + missing flags.** -1 (and negative `intended_balcon_amount`) means "
    "'not available' per the BAF datasheet. Left as numbers, -1 would be read as a real, very small "
    "value. Each affected column gets a `<col>_is_missing` 0/1 flag because missingness is itself "
    "predictive (fraud is 4.6x more common when `prev_address_months_count` is missing). "
    f"Rows are never dropped: {any_missing_share:.0%} of rows are missing at least one of these "
    "fields, so dropping them would leave almost nothing. Feature-level dropping was also rejected: "
    "the mostly-missing columns are among the most informative through their missingness.",
    "2. **Temporal split, no shuffling.** Fraud rate and several feature distributions change over the "
    "eight months, so the model is trained on the past and tested on the future, as it would be "
    "deployed. This is also the BAF paper's protocol, so our numbers are comparable to theirs.",
    f"3. **Dropped columns: {', '.join(f'`{c}`' for c in DROP)}.** Rule (computed on months 0-5 only): "
    "drop a column if it is constant, or if >= 99% of rows share one value AND a Fisher exact test finds "
    "no significant fraud-rate difference for the rare value (p > 0.05). "
    + (f"Near-constant but informative, so kept: {', '.join(f'`{c}`' for c in kept_nc)}. " if kept_nc else "")
    + "See `preprocessing_near_constant.csv`.",
    f"4. **`{TIME_COL}` is not a feature.** It defines the split; test months 6-7 never occur in training, "
    "so a model could not learn anything valid from it.",
    f"5. **One-hot encoding** of {', '.join(f'`{c}`' for c in CATEGORICAL)} -> {len(ONEHOT)} 0/1 columns. "
    "The categories have no natural order, so integer codes would invent one. Levels are learned from "
    "months 0-5; unseen levels would map to all zeros (none occur). No level is dropped: both models are "
    "regularised and keeping every level makes coefficients/importances easier to read.",
    "6. **Scaling and imputation for logistic regression only.** LR gets median imputation + "
    "`StandardScaler`, fitted on training rows only, inside the model pipeline (so the validation "
    "and test months never influence the means/SDs). LightGBM gets the unscaled data with NaN left in: "
    "trees are unaffected by rescaling and learn where to send missing values.",
    f"7. **Final feature set: {len(FEATURES)} features** ({len(NUMERIC)} numeric, {len(BINARY)} binary, "
    f"{len(FLAGS)} missing flags, {len(ONEHOT)} one-hot). Full list in `preprocessing_feature_list.csv`.",
    "8. **No resampling here.** Class imbalance is handled in the models (class weights / "
    "`scale_pos_weight`), and an undersampling comparison is run in 03_models. Resampling is only ever "
    "applied to training rows, never to validation or test.",
    "",
    "## Drift check (PSI, train months 0-5 vs test months 6-7)",
    "",
    f"- Major shift (PSI > 0.25): {', '.join(f'`{c}`' for c in major) or 'none'}.",
    f"- Moderate shift (0.10-0.25): {', '.join(f'`{c}`' for c in moderate) or 'none'}.",
    "- Everything else is stable (PSI < 0.10). Shifted features are a likely source of any drop from "
    "validation to test performance; see `prep_feature_drift_psi.png`.",
    "- The shifted features are mostly rolling counts of applications (`velocity_*`, `zip_count_4w`, "
    "`date_of_birth_distinct_emails_4w`), whose overall level falls month by month (EDA: r = -0.85 "
    "between `month` and `velocity_4w`). After scaling with training statistics, `velocity_4w` in the "
    f"validation month already sits {np.abs(zv.mean(0)).max():.2f} SD away from its training mean. "
    "They are kept for now (the paper uses them), but normalising them per month or dropping them is "
    "a candidate improvement to test in Stage 4.",
]
summary = "\n".join(lines) + "\n"
(RESULTS_DIR / "preprocessing_summary.md").write_text(summary)
print(summary)
print("Saved results/preprocessing_summary.md")
