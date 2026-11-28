"""
04_evaluate.py - Final, one-time evaluation on the test months (6-7).

Uses the models saved by 03_models.py (trained on months 0-5). Nothing in
this script changes those models; the drift experiment in section 8 is an
analysis of possible improvements, reported separately.

Contents
  1. Headline metrics with bootstrap 95% confidence intervals
  2. Confusion matrices at the 5% FPR operating point (and why not accuracy)
  3. Threshold transfer: set the threshold on month 6, apply it to month 7
  4. ROC and precision-recall curves
  5. What the models learned: LightGBM importance, LR coefficients
  6. Fairness: FPR for customer_age < 50 vs >= 50 (predictive equality)
  7. Comparison with the BAF paper's LightGBM benchmark
  8. Drift experiment: can handling the drifting features help?
  9. results/summary.md - the write-up for the report

Run:  python src/04_evaluate.py      (~2 minutes)
"""
from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

from config import (
    AGE_COL, AGE_THRESHOLD, CATEGORICAL, DATA_DIR, MODEL_DIR, RESULTS_DIR, SEED, TARGET,
    TARGET_FPR, TIME_COL, set_seed,
)
from metrics import score_all, threshold_at_fpr
from plot_style import FRAUD, LEGIT, NEUTRAL, SEQUENTIAL, SERIES, SURFACE, TEXT, TEXT_2, apply_style, save

set_seed()
apply_style()


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)


# --------------------------------------------------------------------------
# Paper benchmark (Jesus et al., NeurIPS 2022, arXiv:2211.13358)
# --------------------------------------------------------------------------
# The paper reports LightGBM on Base only graphically (Figure 1: 100 random-
# search LightGBM configurations, trained on months 0-5, tested on months 6-7,
# TPR at 5% FPR with the threshold set on the test months). The values below
# were read from the figure's vector source (results_plot.svg on the arXiv HTML
# page) by mapping marker coordinates to the axis gridlines; both panels of the
# figure give the same values. The text states the top Base models sit
# "around 0.3 FPR ratio". The authors' notebook defines the age groups as
# customer_age >= 50 vs < 50, and the FPR ratio as min(FPR) / max(FPR).
PAPER = {
    "best": 0.558,          # best of 100 (chosen by test TPR -> optimistic)
    "top5_low": 0.552, "top5_high": 0.558, "top5_mean": 0.554,
    "median": 0.529, "mean": 0.526, "worst": 0.448,
    "top5_fpr_ratio_low": 0.32, "top5_fpr_ratio_high": 0.33,
}
CITATION = ("Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R. P., Gama, J., & "
            "Bizarro, P. (2022). Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for "
            "ML Evaluation. Advances in Neural Information Processing Systems (NeurIPS 2022). "
            "arXiv:2211.13358.")

MODELS = {"Logistic regression": "logistic_regression", "LightGBM": "lightgbm",
          "Random forest": "random_forest"}
COLOR = {"Logistic regression": SERIES[0], "LightGBM": SERIES[2], "Random forest": SERIES[6]}
pct1 = PercentFormatter(xmax=1, decimals=0)

# ==========================================================================
# 0. Load test data and models
# ==========================================================================
section("0. Load test months and final models")
feat_info = json.loads((DATA_DIR / "features.json").read_text())
FEATURES = feat_info["features"]
test = pd.read_parquet(DATA_DIR / "test.parquet")
X_te, y_te = test[FEATURES], test[TARGET].to_numpy()
month_te = test[TIME_COL].to_numpy()
print(f"test: {len(test):,} rows, months {sorted(int(m) for m in set(month_te))}, "
      f"{y_te.sum():,} frauds ({y_te.mean():.2%})")

models = {name: joblib.load(MODEL_DIR / f"{f}.joblib") for name, f in MODELS.items()}
scores = {name: m.predict_proba(X_te)[:, 1] for name, m in models.items()}

# ==========================================================================
# 1. Headline metrics + bootstrap confidence intervals
# ==========================================================================
section("1. Test metrics (threshold at 5% FPR set on the test months, as in the paper)")
rows = []
for name, s in scores.items():
    rows.append({"model": name, "months": "6-7", **score_all(y_te, s)})
    for m in sorted(set(month_te)):          # month-by-month view of the same models
        mask = month_te == m
        rows.append({"model": name, "months": str(m), **score_all(y_te[mask], s[mask])})
test_metrics = pd.DataFrame(rows)

# Bootstrap: resample test rows with replacement, recompute every metric.
# Gives a 95% interval for each number and a paired interval for the
# LightGBM - LR difference (same resampled rows for both models).
N_BOOT = 300
rng = np.random.default_rng(SEED)
boot = {name: {"recall_at_5fpr": [], "roc_auc": [], "pr_auc": []} for name in scores}
for _ in range(N_BOOT):
    idx = rng.integers(0, len(y_te), len(y_te))
    yb = y_te[idx]
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(yb, s[idx])
        i = np.searchsorted(fpr, TARGET_FPR, side="right") - 1
        boot[name]["recall_at_5fpr"].append(tpr[i])
        boot[name]["roc_auc"].append(auc(fpr, tpr))
        boot[name]["pr_auc"].append(average_precision_score(yb, s[idx]))
ci = {name: {k: np.percentile(v, [2.5, 97.5]) for k, v in d.items()} for name, d in boot.items()}
for metric in ["recall_at_5fpr", "roc_auc", "pr_auc"]:
    test_metrics[f"{metric}_ci_low"] = test_metrics.apply(
        lambda r: ci[r.model][metric][0] if r.months == "6-7" else np.nan, axis=1)
    test_metrics[f"{metric}_ci_high"] = test_metrics.apply(
        lambda r: ci[r.model][metric][1] if r.months == "6-7" else np.nan, axis=1)
test_metrics.to_csv(RESULTS_DIR / "test_metrics.csv", index=False)

diff = np.array(boot["LightGBM"]["recall_at_5fpr"]) - np.array(boot["Logistic regression"]["recall_at_5fpr"])
diff_ci = np.percentile(diff, [2.5, 97.5])

main = test_metrics[test_metrics.months == "6-7"].set_index("model")
for name, r in main.iterrows():
    print(f"  {name:<20} recall@5%FPR = {r.recall_at_5fpr:.3f} [{r.recall_at_5fpr_ci_low:.3f}, "
          f"{r.recall_at_5fpr_ci_high:.3f}]   ROC-AUC = {r.roc_auc:.3f}   PR-AUC = {r.pr_auc:.3f}")
lift = main.loc["LightGBM", "recall_at_5fpr"] - main.loc["Logistic regression", "recall_at_5fpr"]
print(f"  LightGBM - LR recall: {lift:+.3f}  (paired 95% CI [{diff_ci[0]:+.3f}, {diff_ci[1]:+.3f}])")
print("\nBy month:")
print(test_metrics[test_metrics.months != "6-7"][["model", "months", "recall_at_5fpr", "roc_auc", "pr_auc"]]
      .to_string(index=False, float_format="{:.3f}".format))

val_summary = pd.read_csv(RESULTS_DIR / "validation_summary.csv").set_index("model")

# ==========================================================================
# 2. Confusion matrices at the 5% FPR operating point
# ==========================================================================
section("2. Confusion matrices at the 5% FPR threshold")
cm_rows = []
for name, s in scores.items():
    thr = main.loc[name, "threshold_at_5fpr"]
    pred = s >= thr
    tp = int((pred & (y_te == 1)).sum()); fn = int((~pred & (y_te == 1)).sum())
    fp = int((pred & (y_te == 0)).sum()); tn = int((~pred & (y_te == 0)).sum())
    cm_rows.append({"model": name, "threshold": thr, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                    "flagged": tp + fp, "recall": tp / (tp + fn), "fpr": fp / (fp + tn),
                    "precision": tp / (tp + fp), "accuracy": (tp + tn) / len(y_te),
                    "legit_reviewed_per_fraud_caught": fp / tp})
cm = pd.DataFrame(cm_rows)
always_legit_acc = 1 - y_te.mean()
cm.to_csv(RESULTS_DIR / "test_confusion_matrices.csv", index=False)
print(cm.drop(columns="threshold").to_string(index=False, float_format="{:.3f}".format))
print(f"\nAccuracy of a model that never flags anyone: {always_legit_acc:.3%} - higher than every "
      "model above, while catching zero fraud. This is why accuracy is not used.")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, r in zip(axes, cm.itertuples()):
    mat = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    row_share = mat / mat.sum(axis=1, keepdims=True)
    ax.imshow(row_share, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]:,}\n({row_share[i, j]:.1%} of row)", ha="center", va="center",
                    fontsize=10, color="white" if row_share[i, j] > 0.55 else TEXT)
    ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
    ax.set_yticks([0, 1], ["Legitimate", "Fraud"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{r.model}\nprecision {r.precision:.1%}, recall {r.recall:.1%}", fontsize=11)
    ax.grid(False)
    ax.spines[:].set_visible(False)
fig.suptitle("Confusion matrices on the test months at the 5% FPR threshold "
             "(colour = share of the actual class)", y=1.04)
fig.tight_layout()
save(fig, "eval_confusion_matrices")

# ==========================================================================
# 3. Threshold transfer: month 6 -> month 7
# ==========================================================================
section("3. Threshold set on month 6, applied unchanged to month 7")
# The paper's metric picks the threshold on the test set itself. In practice the
# threshold must be fixed in advance. Fixing it on month 6 and applying it to
# month 7 shows how far the false-positive rate drifts in one month.
tt_rows = []
m6, m7 = month_te == 6, month_te == 7
for name, s in scores.items():
    thr6, rec6, fpr6 = threshold_at_fpr(y_te[m6], s[m6])
    pred7 = s[m7] >= thr6
    y7 = y_te[m7]
    tt_rows.append({
        "model": name, "threshold_from_month6": thr6,
        "month7_fpr": (pred7 & (y7 == 0)).sum() / (y7 == 0).sum(),
        "month7_recall": (pred7 & (y7 == 1)).sum() / (y7 == 1).sum(),
        "month7_recall_if_refit_threshold": threshold_at_fpr(y7, s[m7])[1],
    })
transfer = pd.DataFrame(tt_rows)
transfer.to_csv(RESULTS_DIR / "test_threshold_transfer.csv", index=False)
print(transfer.to_string(index=False, float_format="{:.4f}".format))

# ==========================================================================
# 4. ROC and precision-recall curves
# ==========================================================================
section("4. ROC and precision-recall curves")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4))
for name, s in scores.items():
    fpr, tpr, _ = roc_curve(y_te, s)
    a1.plot(fpr, tpr, color=COLOR[name], label=f"{name} (AUC {main.loc[name, 'roc_auc']:.3f})")
    a1.plot(TARGET_FPR, main.loc[name, "recall_at_5fpr"], "o", color=COLOR[name], markersize=8,
            markeredgecolor="white", markeredgewidth=2)
    prec, rec, _ = precision_recall_curve(y_te, s)
    a2.plot(rec, prec, color=COLOR[name], label=f"{name} (AP {main.loc[name, 'pr_auc']:.3f})")
a1.plot([0, 1], [0, 1], color=NEUTRAL, ls="--", lw=1, label="Random guess")
a1.axvline(TARGET_FPR, color=TEXT_2, ls=":", lw=1)
# Inset: the low-FPR region where the operating point lives.
ins = a1.inset_axes([0.42, 0.30, 0.54, 0.40])
for name, s in scores.items():
    fpr, tpr, _ = roc_curve(y_te, s)
    ins.plot(fpr, tpr, color=COLOR[name], lw=1.5)
    ins.plot(TARGET_FPR, main.loc[name, "recall_at_5fpr"], "o", color=COLOR[name], markersize=7,
             markeredgecolor="white", markeredgewidth=1.5)
ins.axvline(TARGET_FPR, color=TEXT_2, ls=":", lw=1)
ins.set_xlim(0, 0.10); ins.set_ylim(0.2, 0.7)
ins.tick_params(labelsize=7)
ins.set_title("zoom: FPR 0-10% (dots = 5% FPR operating point)", fontsize=8)
a1.indicate_inset_zoom(ins, edgecolor=TEXT_2)
a1.set_xlabel("False-positive rate (legit applicants flagged)")
a1.set_ylabel("True-positive rate (fraud caught = recall)")
a1.set_title("ROC curves, test months 6-7")
a1.legend(loc="lower right")
a1.set_xlim(0, 1); a1.set_ylim(0, 1.01)
a2.axhline(y_te.mean(), color=NEUTRAL, ls="--", lw=1, label=f"Random guess (fraud rate {y_te.mean():.1%})")
a2.set_xlabel("Recall (fraud caught)")
a2.set_ylabel("Precision (share of flagged that are fraud)")
a2.set_title("Precision-recall curves, test months 6-7")
a2.legend(loc="upper right")
a2.set_xlim(0, 1); a2.set_ylim(0, 1.01)
fig.tight_layout()
save(fig, "eval_roc_pr_curves")

# ==========================================================================
# 5. What the models learned
# ==========================================================================
section("5. LightGBM feature importance and LR coefficients")


def parent(feature: str) -> str:
    """Map one-hot columns back to their categorical variable."""
    for c in CATEGORICAL:
        if feature.startswith(f"{c}_"):
            return f"{c} (all levels)"
    return feature


# LightGBM gain importance: total loss reduction contributed by each feature.
# One-hot levels are summed so each categorical variable is ranked as a whole.
booster = models["LightGBM"].booster_
gain = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
imp = (gain.groupby(gain.index.map(parent)).sum() / gain.sum()).sort_values(ascending=False)
imp.rename("gain_share").to_csv(RESULTS_DIR / "lightgbm_feature_importance.csv", index_label="feature")
print("LightGBM top 10 (share of total gain):")
print(imp.head(10).to_string(float_format="{:.1%}".format))

# LR standardised coefficients: change in log-odds per +1 SD of the feature.
lr_pipe = models["Logistic regression"]
lr_names = list(lr_pipe.named_steps["prep"].get_feature_names_out())
assert lr_names == FEATURES, "LR coefficients must line up with the feature list"
coef = pd.Series(lr_pipe.named_steps["clf"].coef_[0], index=lr_names)
coef_tbl = pd.DataFrame({"coefficient": coef, "odds_ratio_per_sd": np.exp(coef)})
coef_tbl = coef_tbl.reindex(coef.abs().sort_values(ascending=False).index)
coef_tbl.to_csv(RESULTS_DIR / "logistic_regression_coefficients.csv", index_label="feature")
print("\nLR top 10 |coefficient| (per +1 SD):")
print(coef_tbl.head(10).to_string(float_format="{:.3f}".format))

TOP = 20
fig, ax = plt.subplots(figsize=(8, 7))
t = imp.head(TOP).iloc[::-1]
ax.barh(t.index, t.values, color=COLOR["LightGBM"], height=0.65)
for y, v in enumerate(t.values):
    ax.text(v, y, f"  {v:.1%}", va="center", fontsize=8, color=TEXT_2)
ax.xaxis.set_major_formatter(pct1)
ax.set_xlim(0, t.max() * 1.18)
ax.set_xlabel("Share of total split gain")
ax.set_title(f"LightGBM: top {TOP} features by gain importance\n(one-hot levels summed per variable)")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", labelsize=8)
save(fig, "eval_lightgbm_feature_importance")

fig, ax = plt.subplots(figsize=(8, 7))
t = coef_tbl.head(TOP).iloc[::-1]
ax.barh(t.index, t.coefficient, color=[FRAUD if v > 0 else LEGIT for v in t.coefficient], height=0.65)
ax.axvline(0, color=TEXT_2, lw=1)
ax.barh([np.nan], [np.nan], color=FRAUD, label="raises fraud score")
ax.barh([np.nan], [np.nan], color=LEGIT, label="lowers fraud score")
ax.legend(loc="lower right")
ax.set_xlabel("Standardised coefficient (change in log-odds per +1 SD)")
ax.set_title(f"Logistic regression: top {TOP} coefficients by magnitude")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", labelsize=8)
save(fig, "eval_lr_coefficients")

# ==========================================================================
# 6. Fairness: predictive equality across age groups
# ==========================================================================
section(f"6. Fairness: FPR for {AGE_COL} < {AGE_THRESHOLD} vs >= {AGE_THRESHOLD}")
# A false positive denies a legitimate customer an account, so the paper uses
# predictive equality: equal FPR across groups. FPR ratio = lower / higher FPR
# (1 = perfectly equal). The age split matches the authors' code (>= 50).
older = test[AGE_COL].to_numpy() >= AGE_THRESHOLD
groups = {f"< {AGE_THRESHOLD}": ~older, f">= {AGE_THRESHOLD}": older}
fair_rows = []
for name, s in scores.items():
    pred = s >= main.loc[name, "threshold_at_5fpr"]
    for g, mask in groups.items():
        neg, pos = mask & (y_te == 0), mask & (y_te == 1)
        fair_rows.append({"model": name, "age_group": g, "n": int(mask.sum()),
                          "fraud_rate": y_te[mask].mean(),
                          "fpr": pred[neg].mean(), "tpr": pred[pos].mean(),
                          "flag_rate": pred[mask].mean()})
fair = pd.DataFrame(fair_rows)
ratio = fair.groupby("model")["fpr"].agg(lambda v: v.min() / v.max()).rename("fpr_ratio")
fair = fair.merge(ratio, on="model")
fair.to_csv(RESULTS_DIR / "test_fairness_age.csv", index=False)
print(fair.to_string(index=False, float_format="{:.4f}".format))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
GCOL = {f"< {AGE_THRESHOLD}": SERIES[2], f">= {AGE_THRESHOLD}": SERIES[6]}
x = np.arange(len(MODELS))
for ax, metric, label in [(axes[0], "fpr", "False-positive rate (legit applicants flagged)"),
                          (axes[1], "tpr", "True-positive rate (fraud caught)")]:
    for i, (g, col) in enumerate(GCOL.items()):
        vals = fair[fair.age_group == g].set_index("model").loc[list(MODELS), metric]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.36, color=col, label=f"age {g}")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1%}", ha="center", va="bottom",
                    fontsize=8, color=TEXT_2)
    ax.set_xticks(x, list(MODELS))
    ax.yaxis.set_major_formatter(pct1)
    ax.set_ylabel(label)
    ax.grid(axis="x", visible=False)
axes[0].axhline(TARGET_FPR, color=TEXT_2, ls=":", lw=1)
axes[0].text(-0.48, TARGET_FPR, "overall 5% FPR", color=TEXT_2, fontsize=8, ha="left", va="bottom")
axes[0].set_ylim(0, fair.fpr.max() * 1.35)
for xi, name in enumerate(MODELS):
    top = fair[fair.model == name].fpr.max()
    axes[0].text(xi, top * 1.12, f"FPR ratio {ratio[name]:.2f}", ha="center", fontsize=9, color=TEXT)
axes[0].set_title("Predictive equality: who gets wrongly flagged?")
axes[1].set_ylim(0, 1)
axes[1].set_title("Fraud caught, by age group")
axes[1].legend(loc="upper left", ncol=2)
fig.suptitle(f"Fairness across age groups at the overall 5% FPR threshold (test months)", y=1.02)
fig.tight_layout()
save(fig, "eval_fairness_age")

# ==========================================================================
# 7. Comparison with the paper
# ==========================================================================
section("7. Comparison with the BAF paper's LightGBM benchmark (Base)")
comp = pd.DataFrame([
    {"source": "Paper - LightGBM, best of 100 (selected on test)", "recall_at_5fpr": PAPER["best"]},
    {"source": "Paper - LightGBM, top-5 of 100 (mean)", "recall_at_5fpr": PAPER["top5_mean"]},
    {"source": "Paper - LightGBM, median of 100", "recall_at_5fpr": PAPER["median"]},
    *[{"source": f"Ours - {name}", "recall_at_5fpr": main.loc[name, "recall_at_5fpr"],
       "ci_low": main.loc[name, "recall_at_5fpr_ci_low"],
       "ci_high": main.loc[name, "recall_at_5fpr_ci_high"]} for name in MODELS],
])
comp.to_csv(RESULTS_DIR / "paper_comparison.csv", index=False)
print(comp.to_string(index=False, float_format="{:.3f}".format))

fig, ax = plt.subplots(figsize=(9, 4.4))
labels = list(comp.source)[::-1]
ypos = {lab: i for i, lab in enumerate(labels)}
# Paper: full spread of the 100 models behind the median marker.
ax.plot([PAPER["worst"], PAPER["best"]], [ypos["Paper - LightGBM, median of 100"]] * 2,
        color=NEUTRAL, lw=6, alpha=0.5, solid_capstyle="round", label="paper: range of 100 models")
for r in comp.itertuples():
    ours = r.source.startswith("Ours")
    col = COLOR[r.source.replace("Ours - ", "")] if ours else TEXT_2
    if ours:
        ax.errorbar(r.recall_at_5fpr, ypos[r.source],
                    xerr=[[r.recall_at_5fpr - r.ci_low], [r.ci_high - r.recall_at_5fpr]],
                    fmt="o", color=col, markersize=9, markeredgecolor="white", markeredgewidth=2,
                    capsize=4, elinewidth=1.5)
    else:
        ax.plot(r.recall_at_5fpr, ypos[r.source], "D", color=col, markersize=8)
    ax.text(r.recall_at_5fpr, ypos[r.source] + 0.28, f"{r.recall_at_5fpr:.3f}", ha="center",
            fontsize=8, color=TEXT_2)
ax.set_yticks(range(len(labels)), labels)
ax.set_xlabel("Recall at 5% FPR on test months 6-7 (ours: with bootstrap 95% CI)")
ax.set_title("Our models vs the BAF paper's LightGBM benchmark (Base dataset)")
ax.legend(loc="lower left")
ax.set_ylim(-0.6, len(labels) - 0.3)
ax.grid(axis="y", visible=False)
save(fig, "eval_paper_comparison")

# ==========================================================================
# 8. Drift experiment (analysis only - final models are unchanged)
# ==========================================================================
section("8. Drift experiment: LightGBM with the drifting features handled")
# Features flagged as major drift (PSI > 0.25) in 02_preprocess.
psi = pd.read_csv(RESULTS_DIR / "preprocessing_drift_psi.csv")
DRIFTED = psi.loc[psi.level == "major", "feature"].tolist()
print(f"Drifted features: {DRIFTED}")
lgb_params = json.loads((RESULTS_DIR / "final_model_params.json").read_text())["lightgbm"]
lgb_params = {k: v for k, v in lgb_params.items() if k not in ("n_estimators", "scale_pos_weight")}
train = pd.read_parquet(DATA_DIR / "train.parquet")
val = pd.read_parquet(DATA_DIR / "val.parquet")


def month_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Replace each drifted feature by its percentile rank within its own month.
    Uses only that month's feature values (no labels), so it is available at
    scoring time once a month's applications are in; it removes level shifts
    while keeping each application's position relative to its peers."""
    out = df.copy()
    for c in DRIFTED:
        out[c] = df.groupby(TIME_COL)[c].rank(pct=True).astype("float32")
    return out


variants = {
    "All features (final model)": (FEATURES, lambda d: d),
    "Drop drifted features": ([f for f in FEATURES if f not in DRIFTED], lambda d: d),
    "Drifted features as within-month rank": (FEATURES, month_rank),
}
drift_rows = []
for vname, (feats, tf) in variants.items():
    tr, va, te = tf(train), tf(val), tf(test)
    spw = float((tr[TARGET] == 0).sum() / (tr[TARGET] == 1).sum())
    # Validation protocol (same as 03): train months 0-4, early stopping on month 5.
    m = lgb.LGBMClassifier(**lgb_params, n_estimators=3000, scale_pos_weight=spw)
    m.fit(tr[feats], tr[TARGET], eval_X=va[feats], eval_y=va[TARGET],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    v = score_all(va[TARGET], m.predict_proba(va[feats])[:, 1])
    # Test protocol: refit on months 0-5 with that tree count, score months 6-7.
    full = pd.concat([tr, va], ignore_index=True)
    spw_full = float((full[TARGET] == 0).sum() / (full[TARGET] == 1).sum())
    m2 = lgb.LGBMClassifier(**lgb_params, n_estimators=int(m.best_iteration_), scale_pos_weight=spw_full)
    m2.fit(full[feats], full[TARGET])
    t_ = score_all(te[TARGET], m2.predict_proba(te[feats])[:, 1])
    drift_rows.append({"variant": vname, "n_features": len(feats), "trees": int(m.best_iteration_),
                       "val_recall_at_5fpr": v["recall_at_5fpr"], "val_pr_auc": v["pr_auc"],
                       "test_recall_at_5fpr": t_["recall_at_5fpr"], "test_pr_auc": t_["pr_auc"]})
    print(f"  {vname:<40} val recall {v['recall_at_5fpr']:.3f} | test recall {t_['recall_at_5fpr']:.3f}"
          f"  (test PR-AUC {t_['pr_auc']:.3f})", flush=True)
drift_tbl = pd.DataFrame(drift_rows)
drift_tbl.to_csv(RESULTS_DIR / "drift_experiment.csv", index=False)

fig, ax = plt.subplots(figsize=(9.5, 4.6))
x = np.arange(len(drift_tbl))
for i, (col_name, lab, col) in enumerate([("val_recall_at_5fpr", "validation (month 5)", NEUTRAL),
                                          ("test_recall_at_5fpr", "test (months 6-7)", COLOR["LightGBM"])]):
    bars = ax.bar(x + (i - 0.5) * 0.38, drift_tbl[col_name], 0.36, color=col, label=lab)
    for b, v in zip(bars, drift_tbl[col_name]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom",
                fontsize=8, color=TEXT_2)
ax.set_xticks(x, [v.replace(" (", "\n(").replace(" as ", "\nas ") for v in drift_tbl.variant], fontsize=9)
ax.set_ylabel("Recall at 5% FPR")
ax.set_ylim(0, drift_tbl[["val_recall_at_5fpr", "test_recall_at_5fpr"]].max().max() * 1.18)
ax.set_title("LightGBM: effect of handling the drifting count features")
ax.legend(loc="upper right", ncol=2)
ax.grid(axis="x", visible=False)
save(fig, "eval_drift_experiment")

# ==========================================================================
# 9. results/summary.md
# ==========================================================================
section("9. Writing results/summary.md")
eda_month = pd.read_csv(RESULTS_DIR / "eda_fraud_rate_by_month.csv")
eda_missing = pd.read_csv(RESULTS_DIR / "eda_missing_values.csv").set_index("column")
split = pd.read_csv(RESULTS_DIR / "preprocessing_split_summary.csv").set_index("split")
imbal = pd.read_csv(RESULTS_DIR / "imbalance_comparison.csv")
imb_p = imbal.pivot(index="model", columns="strategy", values="recall_at_5fpr")

L, G, R = (main.loc[n] for n in MODELS)
cmL, cmG = (cm.set_index("model").loc[n] for n in ["Logistic regression", "LightGBM"])
fG = fair[fair.model == "LightGBM"].set_index("age_group")
yo, ol = f"< {AGE_THRESHOLD}", f">= {AGE_THRESHOLD}"
trG = transfer.set_index("model").loc["LightGBM"]
dt = drift_tbl.set_index("variant")
base_v = dt.loc["All features (final model)"]
val_to_test = {n: main.loc[n, "recall_at_5fpr"] - val_summary.loc[n, "recall_at_5fpr"] for n in MODELS}
top_imp = imp.head(5)
top_pos = coef_tbl[coef_tbl.coefficient > 0].head(4)
top_neg = coef_tbl[coef_tbl.coefficient < 0].head(3)
m6G = test_metrics[(test_metrics.model == "LightGBM") & (test_metrics.months == "6")].iloc[0]
m7G = test_metrics[(test_metrics.model == "LightGBM") & (test_metrics.months == "7")].iloc[0]
gap_to_median = G.recall_at_5fpr - PAPER["median"]
drift_gain = float(gain[gain.index.isin(DRIFTED)].sum() / gain.sum())
base_test = dt.loc["All features (final model)", "test_recall_at_5fpr"]
alt = dt.drop(index="All features (final model)")
if (alt["test_recall_at_5fpr"] > base_test + 0.01).any():
    drift_verdict = (f"*{alt['test_recall_at_5fpr'].idxmax()}* improved test recall by "
                     f"{alt['test_recall_at_5fpr'].max() - base_test:+.3f}.")
else:
    drift_verdict = ("Neither fix improved on the unchanged model: dropping the drifted features cost "
                     f"{dt.loc['Drop drifted features', 'test_recall_at_5fpr'] - base_test:+.3f} test recall "
                     "and within-month ranks matched it "
                     f"({dt.loc['Drifted features as within-month rank', 'test_recall_at_5fpr'] - base_test:+.3f}).")


def within(v, lo, hi):
    return lo <= v <= hi


lines = [
    "# Results summary - Bank Account Fraud (BAF Base)",
    "",
    "ITCS 3156 final project. This file collects the key numbers, observations and possible "
    "improvements for the report. Stage-level detail: `eda_summary.md`, `preprocessing_summary.md`, "
    "`models_summary.md`. All numbers are reproducible with `SEED = 42`.",
    "",
    "## 1. Problem and data",
    "",
    f"- Task: flag fraudulent bank-account applications. Data: BAF *Base* (Jesus et al., 2022), "
    f"1,000,000 applications over 8 months, {eda_month.n_fraud.sum() / eda_month.n.sum():.2%} fraud.",
    f"- Missing values are hidden as sentinels (-1, or negative `intended_balcon_amount`): "
    f"{eda_missing.loc['intended_balcon_amount', 'pct_missing']:.0%} / "
    f"{eda_missing.loc['prev_address_months_count', 'pct_missing']:.0%} / "
    f"{eda_missing.loc['bank_months_count', 'pct_missing']:.0%} missing for `intended_balcon_amount` / "
    "`prev_address_months_count` / `bank_months_count`. Missingness itself predicts fraud "
    f"(up to {eda_missing.fraud_rate_ratio.max():.1f}x).",
    f"- Fraud rate drifts over time: {eda_month.fraud_rate.min():.2%} to {eda_month.fraud_rate.max():.2%} "
    "per month, and rolling-count features (`velocity_*`, `zip_count_4w`, "
    "`date_of_birth_distinct_emails_4w`) shift strongly between training and test months.",
    "",
    "## 2. Method",
    "",
    f"- **Split (temporal, as in the paper):** train months 0-4 ({split.loc['train', 'rows']:,} rows), "
    f"validation month 5 ({split.loc['val', 'rows']:,}), test months 6-7 ({split.loc['test', 'rows']:,}). "
    "Final models are refit on months 0-5; the test months were only used in 04_evaluate.py, to score "
    "those fixed models (plus a separately labelled drift analysis that does not change them).",
    "- **Preprocessing:** sentinels -> NaN + missing flags; constant / uninformative columns dropped; "
    "one-hot categoricals; median imputation + standard scaling for logistic regression only "
    "(fitted on training rows). 54 features.",
    "- **Models:** logistic regression (`class_weight=\"balanced\"`), LightGBM (`scale_pos_weight`), "
    "random forest (`class_weight=\"balanced_subsample\"`), each lightly tuned on the validation month.",
    "- **Metric:** recall (TPR) at 5% false-positive rate, the paper's headline metric, with the "
    "threshold set on the test months exactly as in the authors' code. Also ROC-AUC and PR-AUC.",
    f"- **Why not accuracy:** flagging nobody is {always_legit_acc:.2%} accurate on the test months "
    f"- better than every model here (e.g. LightGBM {cmG.accuracy:.2%} at the 5% FPR threshold) - "
    "while catching zero fraud. With ~1% positives, accuracy rewards ignoring the minority class.",
    "",
    "## 3. Results on the test months (6-7)",
    "",
    "| Model | Recall @ 5% FPR [95% CI] | ROC-AUC | PR-AUC | Precision @ threshold | Validation recall |",
    "|---|---|---:|---:|---:|---:|",
    *[f"| {n} | **{r.recall_at_5fpr:.3f}** [{r.recall_at_5fpr_ci_low:.3f}, {r.recall_at_5fpr_ci_high:.3f}] | "
      f"{r.roc_auc:.3f} | {r.pr_auc:.3f} | {cm.set_index('model').loc[n, 'precision']:.1%} | "
      f"{val_summary.loc[n, 'recall_at_5fpr']:.3f} |" for n, r in main.iterrows()],
    "",
    f"- **LightGBM is the best model**: it catches {G.recall_at_5fpr:.1%} of fraud while flagging 5% of "
    f"legitimate applicants. Its lead over logistic regression is {lift:+.3f} recall "
    f"(paired bootstrap 95% CI [{diff_ci[0]:+.3f}, {diff_ci[1]:+.3f}]"
    + ("), so the difference is statistically clear." if diff_ci[0] > 0 else
       "), which includes zero, so the gap is not statistically clear on this test set.")
    + f" Random forest ({R.recall_at_5fpr:.3f}) does not beat the linear baseline.",
    f"- **In practice:** at this threshold LightGBM flags {int(cmG.flagged):,} applications, of which "
    f"{int(cmG.TP):,} are fraud (precision {cmG.precision:.1%}): about {cmG.legit_reviewed_per_fraud_caught:.0f} "
    f"legitimate applicants are reviewed for every fraud caught. It misses {int(cmG.FN):,} of "
    f"{int(cmG.TP + cmG.FN):,} frauds.",
    "- **Validation vs test:** "
    + ", ".join(f"{n} {val_to_test[n]:+.3f}" for n in MODELS)
    + " recall (test minus validation). "
    + ("Test recall stays within 0.01 of validation for every model, so the models generalise to "
       "unseen later months despite the feature drift found in preprocessing, and there is no sign of "
       "over-fitting to the validation month." if max(abs(v) for v in val_to_test.values()) <= 0.01 else
       "Performance changes from validation to test by more than 0.01 for at least one model, "
       "consistent with the feature drift found in preprocessing."),
    f"- **By month (LightGBM):** recall {m6G.recall_at_5fpr:.3f} in month 6 and {m7G.recall_at_5fpr:.3f} in month 7.",
    "",
    "## 4. Do the models perform as expected? Comparison with the paper",
    "",
    "The BAF paper trains 100 random-search LightGBM configurations on months 0-5 and reports TPR at "
    "5% FPR on months 6-7 (Figure 1; values read from the figure's vector source):",
    "",
    "| | Recall @ 5% FPR |",
    "|---|---:|",
    f"| Paper - best of 100 (chosen on the test set) | {PAPER['best']:.3f} |",
    f"| Paper - top 5 of 100 | {PAPER['top5_low']:.3f}-{PAPER['top5_high']:.3f} |",
    f"| Paper - median / mean of 100 | {PAPER['median']:.3f} / {PAPER['mean']:.3f} |",
    f"| Paper - worst of 100 | {PAPER['worst']:.3f} |",
    f"| **Ours - LightGBM (one model, tuned on month 5)** | **{G.recall_at_5fpr:.3f}** |",
    "",
    f"- Our LightGBM scores {G.recall_at_5fpr:.3f}, {gap_to_median:+.3f} vs the paper's median model and "
    f"{G.recall_at_5fpr - PAPER['best']:+.3f} vs its best. "
    + ("**It performs as expected:** it sits inside the paper's range and close to its typical model. "
       if within(G.recall_at_5fpr, PAPER["worst"], PAPER["best"] + 0.01) else
       "It falls outside the paper's range; see the discussion below. ")
    + "The paper's best/top-5 numbers are optimistic because they are picked by test-set TPR out of "
    "100 tries; a single model selected on a validation month is fairly compared with the median.",
    "- Remaining differences: the paper searches a much wider space (up to 10,000 trees, depth up to "
    "30, GOSS boosting) and passes categoricals natively to LightGBM, while we one-hot encode and "
    "tune only two parameters; our missing-value flags and dropped columns also differ.",
    f"- **Fairness matches the paper's finding:** our LightGBM's FPR ratio is {ratio['LightGBM']:.2f} "
    f"(paper's top models: {PAPER['top5_fpr_ratio_low']:.2f}-{PAPER['top5_fpr_ratio_high']:.2f}). "
    f"Legitimate applicants aged {AGE_THRESHOLD}+ are wrongly flagged {fG.loc[ol, 'fpr']:.1%} of the time "
    f"vs {fG.loc[yo, 'fpr']:.1%} for under-{AGE_THRESHOLD}s, i.e. {fG.loc[ol, 'fpr'] / fG.loc[yo, 'fpr']:.1f}x "
    "more often. All three models show the same pattern (ratios "
    + ", ".join(f"{n} {ratio[n]:.2f}" for n in MODELS) + "). The cause is in the data: fraud is much "
    f"more common among older applicants ({fG.loc[ol, 'fraud_rate']:.1%} vs {fG.loc[yo, 'fraud_rate']:.1%} "
    "in the test months), so a fairness-blind model learns age (and its proxies) as a risk signal.",
    "",
    "## 5. What the models learned",
    "",
    "- **LightGBM** (share of split gain): "
    + ", ".join(f"`{f}` {v:.1%}" for f, v in top_imp.items()) + ".",
    "- **Logistic regression** (log-odds per +1 SD): raises fraud score - "
    + ", ".join(f"`{f}` ({r.coefficient:+.2f})" for f, r in top_pos.iterrows())
    + "; lowers it - " + ", ".join(f"`{f}` ({r.coefficient:+.2f})" for f, r in top_neg.iterrows()) + ".",
    "- Both models put housing status and device OS near the top, matching the EDA's highest-risk "
    "categories (`housing_status=BA`, `device_os=windows`), and both use the missingness / length of "
    "previous-address history, `has_other_cards`, `keep_alive_session` and `name_email_similarity`.",
    f"- `credit_risk_score`, the strongest *single* numeric feature in the EDA, gets only "
    f"{imp.get('credit_risk_score', 0):.1%} of LightGBM's gain and `customer_age` "
    f"{imp.get('customer_age', 0):.1%}: much of their information is also carried by other features "
    "(e.g. `credit_risk_score` correlates 0.61 with `proposed_credit_limit`), so a multivariate model "
    "needs them less than a univariate view suggests.",
    "",
    "## 6. Threshold stability and drift",
    "",
    f"- A threshold fixed on month 6 (FPR 5%) gives LightGBM an FPR of **{trG.month7_fpr:.2%}** on month 7, "
    f"with recall {trG.month7_recall:.3f} (vs {trG.month7_recall_if_refit_threshold:.3f} if the threshold "
    "were re-set on month 7). A deployed model's alert volume therefore moves month to month and the "
    "threshold needs monitoring.",
    "- **Drift experiment (LightGBM, analysis only - the final model is unchanged):**",
    "",
    "| Variant | Validation recall | Test recall | Test PR-AUC |",
    "|---|---:|---:|---:|",
    *[f"| {v} | {r.val_recall_at_5fpr:.3f} | {r.test_recall_at_5fpr:.3f} | {r.test_pr_auc:.3f} |"
      for v, r in dt.iterrows()],
    "",
    f"  {drift_verdict} The drifting features carry only {drift_gain:.1%} of LightGBM's split gain, "
    "so the model relies on them little - which is why their large distribution shift did not "
    "translate into a performance drop. Differences of about +/-0.01 are within noise "
    f"(~{np.sqrt(G.recall_at_5fpr * (1 - G.recall_at_5fpr) / y_te.sum()):.3f} standard error on the test months).",
    "",
    "## 7. Imbalance handling (validation month)",
    "",
    f"- LR: class weights {imb_p.loc['Logistic regression', 'class weights']:.3f} vs none "
    f"{imb_p.loc['Logistic regression', 'none']:.3f} vs undersampling "
    f"{imb_p.loc['Logistic regression', 'undersample 1:1']:.3f} recall - class weights help a linear model.",
    f"- LightGBM: class weights {imb_p.loc['LightGBM', 'class weights']:.3f} vs none "
    f"{imb_p.loc['LightGBM', 'none']:.3f} vs undersampling {imb_p.loc['LightGBM', 'undersample 1:1']:.3f} "
    "- all within noise; ranking metrics are barely affected by re-weighting. Undersampling discards "
    "98% of legit rows for no gain.",
    "",
    "## 8. Limitations",
    "",
    "- One test period (two months, ~2,900 frauds), so recall has a CI of roughly +/-0.02.",
    "- The headline metric sets the threshold on the test data (paper protocol); section 6 shows the "
    "realistic, pre-set threshold behaves differently.",
    "- Light tuning (2 LightGBM parameters vs the paper's 100-configuration random search).",
    "- Base is a synthetic (privacy-preserving) dataset generated from real data, so absolute numbers "
    "may not transfer to a real bank.",
    "",
    "## 9. What could improve the models",
    "",
    "1. **Handle drift explicitly.** Retrain on a rolling window or weight recent months more; "
    "monitor PSI of the `velocity_*` features; re-calibrate the threshold every month (section 6). "
    "Simply dropping or rank-normalising the drifting features did not help here, so the bigger "
    "lever is the threshold (which did drift) and more frequent retraining.",
    "2. **Cost-based threshold.** Choose the operating point from the business cost of a missed fraud vs "
    "a manual review instead of a fixed 5% FPR; report precision and alert volume alongside recall.",
    "3. **Feature engineering.** Ratios such as `proposed_credit_limit / income`, interactions "
    "(e.g. housing status x device OS), counts of missing fields per application, and log transforms "
    "or splines for skewed features in logistic regression (age and credit risk act non-linearly).",
    "4. **Stronger tuning and models.** A wider LightGBM search (learning rate, depth, regularisation, "
    "more trees), native categorical handling, CatBoost/XGBoost, and a blend of LightGBM with LR.",
    "5. **Fairness.** Equalise FPR across age groups with group-specific thresholds or fairness-"
    "constrained training (e.g. FairGBM; Cruz et al., ICLR 2023, also from Feedzai). Simply dropping "
    "`customer_age` is not enough because other features act as proxies.",
    "6. **Calibration.** Class weights inflate predicted probabilities; if probabilities are needed "
    "(not just rankings), apply Platt or isotonic calibration on a held-out month.",
    "",
    "## Reference",
    "",
    CITATION,
    "",
    "## Figures",
    "",
    "`figures/eda_*.png` (exploration), `figures/prep_feature_drift_psi.png` (drift), "
    "`figures/model_*.png` (tuning, imbalance), `figures/eval_roc_pr_curves.png`, "
    "`eval_confusion_matrices.png`, `eval_lightgbm_feature_importance.png`, `eval_lr_coefficients.png`, "
    "`eval_fairness_age.png`, `eval_paper_comparison.png`, `eval_drift_experiment.png`.",
]
(RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n")
print("Saved results/summary.md")
