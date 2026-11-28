"""Score the final models on the test months (6-7).

Metrics with bootstrap confidence intervals, confusion matrices, ROC/PR
curves, what each model learned, FPR by age group, a comparison with the BAF
paper, and two experiments: how a threshold set on month 6 holds up in month 7,
and whether handling the drifting features helps LightGBM.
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
from plot_style import FRAUD, LEGIT, NEUTRAL, SEQUENTIAL, SERIES, TEXT, TEXT_2, apply_style, save

set_seed()
apply_style()


def header(title: str) -> None:
    print(f"\n== {title} ==", flush=True)


# LightGBM on Base from Jesus et al. (2022), arXiv:2211.13358. The paper only
# shows these in Figure 1 (100 random-search configs, train months 0-5, test
# 6-7), so they were read off the figure. "best" is picked on the test set.
PAPER = {
    "best": 0.558,
    "top5_low": 0.552, "top5_high": 0.558, "top5_mean": 0.554,
    "median": 0.529, "mean": 0.526, "worst": 0.448,
    "top5_fpr_ratio_low": 0.32, "top5_fpr_ratio_high": 0.33,
}

MODELS = {"Logistic regression": "logistic_regression", "LightGBM": "lightgbm",
          "Random forest": "random_forest"}
COLOR = {"Logistic regression": SERIES[0], "LightGBM": SERIES[2], "Random forest": SERIES[6]}
pct1 = PercentFormatter(xmax=1, decimals=0)

FEATURES = json.loads((DATA_DIR / "features.json").read_text())["features"]
test = pd.read_parquet(DATA_DIR / "test.parquet")
X_te, y_te = test[FEATURES], test[TARGET].to_numpy()
month_te = test[TIME_COL].to_numpy()
print(f"test: {len(test):,} rows, months {sorted(int(m) for m in set(month_te))}, "
      f"{y_te.sum():,} frauds ({y_te.mean():.2%})")

models = {name: joblib.load(MODEL_DIR / f"{f}.joblib") for name, f in MODELS.items()}
scores = {name: m.predict_proba(X_te)[:, 1] for name, m in models.items()}

# --- Metrics --------------------------------------------------------------
# As in the paper, the 5% FPR threshold is set on the test months themselves.
header("Test metrics")
rows = []
for name, s in scores.items():
    rows.append({"model": name, "months": "6-7", **score_all(y_te, s)})
    for m in sorted(set(month_te)):
        mask = month_te == m
        rows.append({"model": name, "months": str(m), **score_all(y_te[mask], s[mask])})
test_metrics = pd.DataFrame(rows)

# Bootstrap the test rows for 95% intervals. Resampling the same rows for every
# model also gives a paired interval for the LightGBM - LR gap.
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
    print(f"{name:<20} recall@5%FPR {r.recall_at_5fpr:.3f} [{r.recall_at_5fpr_ci_low:.3f}, "
          f"{r.recall_at_5fpr_ci_high:.3f}]  ROC-AUC {r.roc_auc:.3f}  PR-AUC {r.pr_auc:.3f}")
lift = main.loc["LightGBM", "recall_at_5fpr"] - main.loc["Logistic regression", "recall_at_5fpr"]
print(f"LightGBM - LR: {lift:+.3f} (95% CI [{diff_ci[0]:+.3f}, {diff_ci[1]:+.3f}])")
print(test_metrics[test_metrics.months != "6-7"][["model", "months", "recall_at_5fpr", "roc_auc", "pr_auc"]]
      .to_string(index=False, float_format="{:.3f}".format))

# --- Confusion matrices ---------------------------------------------------
header("Confusion matrices at 5% FPR")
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
cm.to_csv(RESULTS_DIR / "test_confusion_matrices.csv", index=False)
print(cm.drop(columns="threshold").to_string(index=False, float_format="{:.3f}".format))
# Flagging nobody beats every model on accuracy, which is why it isn't used.
print(f"Accuracy if nobody is flagged: {1 - y_te.mean():.3%}")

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

# --- Does a fixed threshold hold up? --------------------------------------
# In practice the threshold has to be chosen before the data arrives, so set it
# on month 6 and see what FPR and recall it actually gives on month 7.
header("Threshold from month 6 applied to month 7")
tt_rows = []
m6, m7 = month_te == 6, month_te == 7
for name, s in scores.items():
    thr6 = threshold_at_fpr(y_te[m6], s[m6])[0]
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

# --- ROC and PR curves ----------------------------------------------------
header("Curves")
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

# --- What the models learned ----------------------------------------------
header("Feature importance and coefficients")


def parent(feature: str) -> str:
    """Group one-hot columns under their original variable."""
    for c in CATEGORICAL:
        if feature.startswith(f"{c}_"):
            return f"{c} (all levels)"
    return feature


booster = models["LightGBM"].booster_
gain = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
imp = (gain.groupby(gain.index.map(parent)).sum() / gain.sum()).sort_values(ascending=False)
imp.rename("gain_share").to_csv(RESULTS_DIR / "lightgbm_feature_importance.csv", index_label="feature")
print(imp.head(10).to_string(float_format="{:.1%}".format))

lr_pipe = models["Logistic regression"]
lr_names = list(lr_pipe.named_steps["prep"].get_feature_names_out())
assert lr_names == FEATURES
coef = pd.Series(lr_pipe.named_steps["clf"].coef_[0], index=lr_names)
coef_tbl = pd.DataFrame({"coefficient": coef, "odds_ratio_per_sd": np.exp(coef)})
coef_tbl = coef_tbl.reindex(coef.abs().sort_values(ascending=False).index)
coef_tbl.to_csv(RESULTS_DIR / "logistic_regression_coefficients.csv", index_label="feature")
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

# --- Fairness by age ------------------------------------------------------
# A false positive means a legitimate customer gets turned away, so compare FPR
# across age groups (the paper's "predictive equality"). Ratio = lower / higher
# FPR, so 1.0 is equal. Same >= 50 split as the authors' code.
header(f"FPR by age (< {AGE_THRESHOLD} vs >= {AGE_THRESHOLD})")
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
fig.suptitle("Fairness across age groups at the overall 5% FPR threshold (test months)", y=1.02)
fig.tight_layout()
save(fig, "eval_fairness_age")

# --- Comparison with the paper --------------------------------------------
header("Paper comparison")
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

# --- Drift experiment -----------------------------------------------------
# Would LightGBM do better if the drifting count features (PSI > 0.25 in
# 02_preprocess) were dropped, or replaced by their rank within each month?
# The final models above are not changed by this.
header("Drift experiment (LightGBM)")
psi = pd.read_csv(RESULTS_DIR / "preprocessing_drift_psi.csv")
DRIFTED = psi.loc[psi.level == "major", "feature"].tolist()
print(f"drifting features: {DRIFTED}")
lgb_params = json.loads((RESULTS_DIR / "final_model_params.json").read_text())["lightgbm"]
lgb_params = {k: v for k, v in lgb_params.items() if k not in ("n_estimators", "scale_pos_weight")}
train = pd.read_parquet(DATA_DIR / "train.parquet")
val = pd.read_parquet(DATA_DIR / "val.parquet")


def month_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Each drifting feature becomes its percentile within its own month,
    which removes the month-to-month level shift (needs no labels)."""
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
    # same protocol as 03: tune trees on month 5, then refit on 0-5 and score 6-7
    spw = float((tr[TARGET] == 0).sum() / (tr[TARGET] == 1).sum())
    m = lgb.LGBMClassifier(**lgb_params, n_estimators=3000, scale_pos_weight=spw)
    m.fit(tr[feats], tr[TARGET], eval_X=va[feats], eval_y=va[TARGET],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    v = score_all(va[TARGET], m.predict_proba(va[feats])[:, 1])
    full = pd.concat([tr, va], ignore_index=True)
    spw_full = float((full[TARGET] == 0).sum() / (full[TARGET] == 1).sum())
    m2 = lgb.LGBMClassifier(**lgb_params, n_estimators=int(m.best_iteration_), scale_pos_weight=spw_full)
    m2.fit(full[feats], full[TARGET])
    t_ = score_all(te[TARGET], m2.predict_proba(te[feats])[:, 1])
    drift_rows.append({"variant": vname, "n_features": len(feats), "trees": int(m.best_iteration_),
                       "val_recall_at_5fpr": v["recall_at_5fpr"], "val_pr_auc": v["pr_auc"],
                       "test_recall_at_5fpr": t_["recall_at_5fpr"], "test_pr_auc": t_["pr_auc"]})
    print(f"{vname:<40} val {v['recall_at_5fpr']:.3f} | test {t_['recall_at_5fpr']:.3f} "
          f"(test PR-AUC {t_['pr_auc']:.3f})", flush=True)
drift_tbl = pd.DataFrame(drift_rows)
drift_tbl.to_csv(RESULTS_DIR / "drift_experiment.csv", index=False)
print(f"share of LightGBM gain from drifting features: "
      f"{gain[gain.index.isin(DRIFTED)].sum() / gain.sum():.1%}")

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
