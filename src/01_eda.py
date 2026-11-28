"""Exploratory analysis of BAF Base: class balance, missing values, feature
distributions, fraud rate by category and month, and correlations.

Writes figures/eda_*.png and results/eda_*.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
from sklearn.metrics import roc_auc_score

from config import (
    AGE_COL, CATEGORICAL, RESULTS_DIR, SENTINEL_COLS, SENTINEL_MINUS_ONE,
    SENTINEL_NEGATIVE, TARGET, TIME_COL, raw_data_path, set_seed,
)
from plot_style import DIVERGING, FRAUD, LEGIT, NEUTRAL, SERIES, TEXT_2, apply_style, save

set_seed()
apply_style()
pct = PercentFormatter(xmax=1, decimals=1)
thousands = FuncFormatter(lambda x, _: f"{x / 1e3:,.0f}k")


def header(title: str) -> None:
    print(f"\n== {title} ==")


path = raw_data_path()
df = pd.read_csv(path)
print(f"Loaded {path.name}: {df.shape[0]:,} rows x {df.shape[1]} columns")

NUMERIC = [c for c in df.columns if c not in CATEGORICAL + [TARGET]]
BINARY = [c for c in NUMERIC if df[c].nunique() == 2]
CONTINUOUS = [c for c in NUMERIC if c not in BINARY + [TIME_COL]]

# --- Overview -------------------------------------------------------------
header("Columns")
overview = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "n_unique": df.nunique(),
    "top_value_share": [df[c].value_counts(normalize=True).iloc[0] for c in df],
    "min": [df[c].min() if c not in CATEGORICAL else np.nan for c in df],
    "max": [df[c].max() if c not in CATEGORICAL else np.nan for c in df],
    "n_negative": [(df[c] < 0).sum() if c not in CATEGORICAL else np.nan for c in df],
})
overview.index.name = "column"
overview.to_csv(RESULTS_DIR / "eda_column_overview.csv")
with pd.option_context("display.width", 160, "display.max_rows", 50,
                       "display.float_format", "{:,.4g}".format):
    print(overview)
print(f"\n{len(CATEGORICAL)} categorical, {len(BINARY)} binary, {len(CONTINUOUS)} numeric, "
      f"plus {TIME_COL} and the target")

near_constant = [c for c in overview.index[overview["top_value_share"] >= 0.99] if c != TARGET]
print(f"Columns with one value in >= 99% of rows: {near_constant}")

# --- Class balance --------------------------------------------------------
header("Class balance")
counts = df[TARGET].value_counts().sort_index()
fraud_rate = df[TARGET].mean()
print(counts.to_string())
print(f"Fraud rate: {fraud_rate:.4%} (about 1 in {1 / fraud_rate:,.0f})")

fig, ax = plt.subplots(figsize=(6.5, 2.6))
ax.barh(["Legitimate (0)", "Fraud (1)"], counts.values, color=[LEGIT, FRAUD], height=0.55)
for i, v in enumerate(counts.values):
    ax.text(v, i, f"  {v:,}  ({v / len(df):.2%})", va="center", color=TEXT_2, fontsize=9)
ax.set_xlim(0, counts.max() * 1.3)
ax.xaxis.set_major_formatter(thousands)
ax.set_xlabel("Number of applications")
ax.set_title("Class balance: fraud is ~1% of applications")
ax.grid(axis="y", visible=False)
save(fig, "eda_class_balance")

# --- Missing values -------------------------------------------------------
# The file has no NaNs; missing values are coded as -1 (or < 0 for
# intended_balcon_amount), so they have to be found by value.
header("Missing values")
print(f"NaN cells in the raw file: {int(df.isna().sum().sum())}")

rows = []
for c in SENTINEL_COLS:
    miss = df[c] < 0 if c in SENTINEL_NEGATIVE else df[c] == -1
    rows.append({
        "column": c,
        "sentinel": "< 0" if c in SENTINEL_NEGATIVE else "-1",
        "n_missing": int(miss.sum()),
        "pct_missing": miss.mean(),
        "fraud_rate_if_missing": df.loc[miss, TARGET].mean(),
        "fraud_rate_if_present": df.loc[~miss, TARGET].mean(),
    })
missing = pd.DataFrame(rows).sort_values("pct_missing", ascending=False)
missing["fraud_rate_ratio"] = missing["fraud_rate_if_missing"] / missing["fraud_rate_if_present"]
missing.to_csv(RESULTS_DIR / "eda_missing_values.csv", index=False)
with pd.option_context("display.width", 160, "display.float_format", "{:,.4f}".format):
    print(missing.to_string(index=False))

# These two also go negative, but those are real values in the datasheet's range.
for c in ["velocity_6h", "credit_risk_score"]:
    print(f"{c}: {(df[c] < 0).sum():,} negative values (valid), min = {df[c].min():.2f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
m = missing.iloc[::-1]
axes[0].barh(m["column"], m["pct_missing"], color=SERIES[6], height=0.6)
for y, v in enumerate(m["pct_missing"]):
    axes[0].text(v, y, f"  {v:.1%}", va="center", fontsize=8, color=TEXT_2)
axes[0].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
axes[0].set_xlim(0, 1)
axes[0].set_xlabel("Share of rows missing (sentinel value)")
axes[0].set_title("How much is missing")
axes[0].grid(axis="y", visible=False)

y = np.arange(len(m))
h = 0.38
axes[1].barh(y + h / 2, m["fraud_rate_if_present"], h, color=NEUTRAL, label="Value present")
axes[1].barh(y - h / 2, m["fraud_rate_if_missing"], h, color=SERIES[6], label="Value missing")
axes[1].axvline(fraud_rate, color=TEXT_2, ls="--", lw=1, label="Overall fraud rate")
axes[1].set_yticks(y, m["column"])
axes[1].xaxis.set_major_formatter(pct)
axes[1].set_xlabel("Fraud rate")
axes[1].set_title("Missingness is informative: fraud rate differs")
axes[1].legend(loc="lower right")
axes[1].grid(axis="y", visible=False)
fig.suptitle("Missing values encoded as sentinels", y=1.02)
fig.tight_layout()
save(fig, "eda_missing_values")

# Copy with sentinels as NaN, so -1 doesn't distort the plots and correlations below.
clean = df.copy()
for c in SENTINEL_MINUS_ONE:
    clean.loc[clean[c] == -1, c] = np.nan
for c in SENTINEL_NEGATIVE:
    clean.loc[clean[c] < 0, c] = np.nan

# --- Distributions, fraud vs legitimate -----------------------------------
header("Numeric features by class (medians)")
KEY_NUMERIC = [
    "income", "name_email_similarity", "credit_risk_score", "proposed_credit_limit",
    "current_address_months_count", "prev_address_months_count", "days_since_request",
    "zip_count_4w", "velocity_6h", "date_of_birth_distinct_emails_4w",
    "session_length_in_minutes", "bank_branch_count_8w",
]
is_fraud = clean[TARGET] == 1
desc = clean.groupby(TARGET)[KEY_NUMERIC].median().T
desc.columns = ["median_legit", "median_fraud"]
print(desc.to_string(float_format="{:,.3f}".format))

# Very skewed features go on a log axis. days_since_request is mostly < 1 day
# so it uses log10; the counts include zeros so they use log(1 + x).
LOG_SCALE = {"bank_branch_count_8w": ("log(1 + {})", np.log1p),
             "zip_count_4w": ("log(1 + {})", np.log1p),
             "days_since_request": ("log10({})", np.log10)}

fig, axes = plt.subplots(3, 4, figsize=(15, 9.5))
for ax, c in zip(axes.ravel(), KEY_NUMERIC):
    s = clean[c].dropna()
    legit_v = clean.loc[~is_fraud, c].dropna()
    fraud_v = clean.loc[is_fraud, c].dropna()

    if s.nunique() <= 15:
        # Few distinct values (income deciles, credit-limit tiers): bars work better.
        levels = np.sort(s.unique())
        x = np.arange(len(levels))
        share_l = legit_v.value_counts(normalize=True).reindex(levels, fill_value=0)
        share_f = fraud_v.value_counts(normalize=True).reindex(levels, fill_value=0)
        ax.bar(x - 0.2, share_l, 0.4, color=LEGIT, label="Legitimate")
        ax.bar(x + 0.2, share_f, 0.4, color=FRAUD, label="Fraud")
        ax.set_xticks(x, [f"{v:g}" for v in levels], rotation=45 if len(levels) > 9 else 0)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_ylabel("Share of class")
        ax.grid(axis="x", visible=False)
        ax.set_title(c, fontsize=10)
    else:
        hi = s.quantile(0.995)
        title_fmt, transform = LOG_SCALE.get(c, ("{}", lambda v: v))
        lo_t, hi_t = transform(s.min()), transform(hi)
        # small-range integers get one bin per value, otherwise the histogram aliases
        is_int = c not in LOG_SCALE and (s % 1 == 0).all() and hi - s.min() <= 60
        bins = np.arange(s.min(), hi + 2) - 0.5 if is_int else np.linspace(lo_t, hi_t, 41)
        kw = dict(bins=bins, density=True, histtype="step", linewidth=2)
        ax.hist(transform(legit_v.clip(upper=hi)), color=LEGIT, label="Legitimate", **kw)
        ax.hist(transform(fraud_v.clip(upper=hi)), color=FRAUD, label="Fraud", **kw)
        ax.set_ylabel("Density")
        ax.set_title(title_fmt.format(c), fontsize=10)
    ax.tick_params(labelsize=8)
axes[0, 0].legend(loc="upper left")
fig.suptitle("Numeric features: fraud vs legitimate (each class normalised separately; "
             "sentinels removed; top 0.5% clipped)", y=1.0)
fig.tight_layout()
save(fig, "eda_numeric_distributions")

# --- Fraud rate by category and age ---------------------------------------
header("Fraud rate by category")
cat_rows = []
for c in CATEGORICAL + [AGE_COL]:
    g = df.groupby(c)[TARGET].agg(n="size", fraud_rate="mean").reset_index()
    g.insert(0, "feature", c)
    cat_rows.append(g.rename(columns={c: "level"}))
cat_tbl = pd.concat(cat_rows, ignore_index=True)
cat_tbl["lift_vs_overall"] = cat_tbl["fraud_rate"] / fraud_rate
cat_tbl.to_csv(RESULTS_DIR / "eda_fraud_rate_by_category.csv", index=False)
with pd.option_context("display.float_format", "{:,.4f}".format):
    print(cat_tbl.to_string(index=False))

fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for ax, c in zip(axes.ravel(), CATEGORICAL + [AGE_COL]):
    g = cat_tbl[cat_tbl.feature == c]
    if c != AGE_COL:
        g = g.sort_values("fraud_rate", ascending=False)
    x = np.arange(len(g))
    ax.bar(x, g["fraud_rate"], color=FRAUD, width=0.65)
    ax.axhline(fraud_rate, color=TEXT_2, ls="--", lw=1)
    ax.text(len(g) - 0.5, fraud_rate, "overall", color=TEXT_2, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(x, [f"{lvl}\nn={n / 1e3:,.0f}k" if n >= 1e3 else f"{lvl}\nn={n}"
                      for lvl, n in zip(g["level"], g["n"])],
                  fontsize=7 if len(g) > 7 else 8)
    ax.yaxis.set_major_formatter(pct)
    ax.set_ylabel("Fraud rate")
    ax.set_title(c)
    ax.grid(axis="x", visible=False)
fig.suptitle("Fraud rate by category (dashed line = overall rate)", y=1.0)
fig.tight_layout()
save(fig, "eda_fraud_rate_categorical")

bin_tbl = (df.melt(id_vars=TARGET, value_vars=BINARY)
             .groupby(["variable", "value"])[TARGET].agg(n="size", fraud_rate="mean")
             .reset_index())
bin_tbl.to_csv(RESULTS_DIR / "eda_fraud_rate_by_binary.csv", index=False)
piv = bin_tbl.pivot(index="variable", columns="value", values="fraud_rate")
piv = piv.loc[(piv[1] - piv[0]).abs().sort_values().index]
fig, ax = plt.subplots(figsize=(8, 4))
y = np.arange(len(piv))
ax.barh(y + 0.19, piv[0], 0.38, color=NEUTRAL, label="flag = 0")
ax.barh(y - 0.19, piv[1], 0.38, color=FRAUD, label="flag = 1")
ax.axvline(fraud_rate, color=TEXT_2, ls="--", lw=1)
ax.set_yticks(y, piv.index)
ax.xaxis.set_major_formatter(pct)
ax.set_xlabel("Fraud rate")
ax.set_title("Fraud rate by binary flag (dashed line = overall rate)")
ax.legend(loc="lower right")
ax.grid(axis="y", visible=False)
save(fig, "eda_fraud_rate_binary")

# --- By month -------------------------------------------------------------
header("By month")
by_month = df.groupby(TIME_COL)[TARGET].agg(n="size", n_fraud="sum", fraud_rate="mean")
by_month["split"] = ["train"] * 5 + ["validation"] + ["test"] * 2
by_month.to_csv(RESULTS_DIR / "eda_fraud_rate_by_month.csv")
print(by_month.to_string(float_format="{:,.4f}".format))

fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"hspace": 0.12})
split_color = {"train": LEGIT, "validation": SERIES[2], "test": SERIES[6]}
a1.bar(by_month.index, by_month["n"], color=[split_color[s] for s in by_month["split"]], width=0.65)
a1.yaxis.set_major_formatter(thousands)
a1.set_ylabel("Applications")
a1.set_title("Volume and fraud rate by month (bar colour = split used later)")
for s, col in split_color.items():
    a1.bar([np.nan], [np.nan], color=col, label=s)
a1.legend(loc="upper right", ncol=3)
a1.grid(axis="x", visible=False)
a2.plot(by_month.index, by_month["fraud_rate"], color=FRAUD, marker="o", markersize=8,
        markeredgecolor="white", markeredgewidth=2)
a2.axhline(fraud_rate, color=TEXT_2, ls="--", lw=1)
for mth, r in by_month["fraud_rate"].items():
    below = r < fraud_rate
    a2.annotate(f"{r:.2%}", (mth, r), xytext=(0, -12 if below else 10),
                textcoords="offset points", ha="center",
                va="top" if below else "bottom", fontsize=8, color=TEXT_2)
a2.text(7.45, fraud_rate, "overall", color=TEXT_2, fontsize=8, ha="right", va="bottom")
a2.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
a2.set_ylim(0, by_month["fraud_rate"].max() * 1.3)
a2.set_ylabel("Fraud rate")
a2.set_xlabel("Month")
a2.set_xticks(by_month.index)
save(fig, "eda_fraud_rate_by_month")

# --- Correlations ---------------------------------------------------------
header("Correlations")
corr_cols = [c for c in NUMERIC if clean[c].nunique() > 1] + [TARGET]
corr = clean[corr_cols].corr(method="pearson")
corr.to_csv(RESULTS_DIR / "eda_correlation_matrix.csv")

fig, ax = plt.subplots(figsize=(13, 11))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
im = ax.imshow(np.ma.masked_array(corr.values, mask), cmap=DIVERGING, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
for i in range(len(corr)):
    for j in range(i):
        v = corr.values[i, j]
        if abs(v) >= 0.15:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.5 else "#0b0b0b")
ax.grid(False)
ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.7)
cb.set_label("Pearson correlation")
ax.set_title("Correlation heatmap of numeric features (|r| >= 0.15 labelled)")
save(fig, "eda_correlation_heatmap")

lower = ~np.triu(np.ones((len(corr) - 1,) * 2, bool))
pairs = (corr.drop(index=TARGET, columns=TARGET).where(lower)
             .stack().rename("r").reset_index())
pairs["abs_r"] = pairs["r"].abs()
print("Strongest feature pairs:")
print(pairs.sort_values("abs_r", ascending=False).head(8)[["level_0", "level_1", "r"]]
      .to_string(index=False, float_format="{:.3f}".format))

# Single-feature ROC-AUC, folded so 0.5 = no signal regardless of direction.
uni = []
for c in corr_cols[:-1]:
    s = clean[c]
    ok = s.notna()
    auc = roc_auc_score(clean.loc[ok, TARGET], s[ok])
    uni.append({"feature": c, "corr_with_fraud": corr.loc[c, TARGET],
                "univariate_auc": max(auc, 1 - auc),
                "direction": "higher -> more fraud" if auc >= 0.5 else "lower -> more fraud"})
uni = pd.DataFrame(uni).sort_values("univariate_auc", ascending=False)
uni.to_csv(RESULTS_DIR / "eda_target_correlation.csv", index=False)
print("\nSingle-feature signal:")
print(uni.to_string(index=False, float_format="{:.3f}".format))

fig, ax = plt.subplots(figsize=(8, 6.5))
u = uni.iloc[::-1]
colors = [FRAUD if d.startswith("higher") else LEGIT for d in u["direction"]]
ax.barh(u["feature"], u["univariate_auc"] - 0.5, left=0.5, color=colors, height=0.65)
ax.set_xlim(0.5, max(0.75, u["univariate_auc"].max() + 0.03))
ax.set_xlabel("Single-feature ROC-AUC  (0.5 = no signal)")
ax.set_title("Which single features separate fraud best?")
ax.barh([np.nan], [np.nan], color=FRAUD, label="higher value -> more fraud")
ax.barh([np.nan], [np.nan], color=LEGIT, label="lower value -> more fraud")
ax.legend(loc="lower right")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", labelsize=8)
save(fig, "eda_univariate_auc")
