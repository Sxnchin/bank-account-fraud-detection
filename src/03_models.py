"""
03_models.py - Train, tune and save the fraud models.

Models and why
  1. Logistic regression (class_weight="balanced")
     An interpretable linear baseline: one coefficient per feature, fast, and
     the standard reference point. If a complex model cannot beat it, the
     complexity is not worth it.
  2. LightGBM (scale_pos_weight = #legit / #fraud)
     Gradient-boosted trees: captures non-linear effects and feature
     interactions (EDA showed weak linear correlations but clear non-linear
     patterns), handles NaN natively, needs no scaling, and is the model the
     BAF paper reports as its strongest baseline on this data.
  3. Random forest (class_weight="balanced_subsample")   [optional third]
     Bagged trees: a non-linear model that is built very differently from
     boosting (independent deep trees, averaged), so it shows whether
     LightGBM's gains come from trees in general or from boosting.

Protocol (no test data is used in this script)
  - Tune on train (months 0-4), score on validation (month 5).
  - Selection criterion: validation recall at 5% FPR (tie-break: PR-AUC).
  - Compare imbalance strategies: none vs class weights vs random undersampling.
  - Refit the chosen configuration of each model on months 0-5 and save it
    to models/ for 04_evaluate.py.

Run:  python src/03_models.py      (~10 minutes on a laptop)
"""
from __future__ import annotations

import json
import time
import warnings

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import DATA_DIR, MODEL_DIR, RESULTS_DIR, SEED, TARGET, set_seed
from metrics import score_all
from plot_style import NEUTRAL, SERIES, TEXT_2, apply_style, save
from preprocessing import make_lr_preprocessor

set_seed()
apply_style()
warnings.filterwarnings("error", category=ConvergenceWarning)   # fail loudly if LR does not converge


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)


# ==========================================================================
# 0. Data
# ==========================================================================
section("0. Load processed splits")
FEATURES = json.loads((DATA_DIR / "features.json").read_text())["features"]
train = pd.read_parquet(DATA_DIR / "train.parquet")
val = pd.read_parquet(DATA_DIR / "val.parquet")
X_tr, y_tr = train[FEATURES], train[TARGET]
X_va, y_va = val[FEATURES], val[TARGET]
NEG_POS = float((y_tr == 0).sum() / (y_tr == 1).sum())
print(f"train: {X_tr.shape}, fraud {y_tr.mean():.3%} | val: {X_va.shape}, fraud {y_va.mean():.3%}")
print(f"legit:fraud ratio in train = {NEG_POS:.1f} -> LightGBM scale_pos_weight")


def undersample(X: pd.DataFrame, y: pd.Series, neg_per_pos: float = 1.0, seed: int = SEED):
    """Keep every fraud row and a random sample of legit rows (training data only)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y.values == 1)
    neg_idx = np.flatnonzero(y.values == 0)
    keep_neg = rng.choice(neg_idx, size=int(len(pos_idx) * neg_per_pos), replace=False)
    idx = np.sort(np.concatenate([pos_idx, keep_neg]))
    return X.iloc[idx], y.iloc[idx]


# --------------------------------------------------------------------------
# Model factories
# --------------------------------------------------------------------------
def make_lr(C: float, class_weight="balanced") -> Pipeline:
    """LR = (train-fitted median imputer + StandardScaler) -> L2-regularised logistic regression."""
    return Pipeline([
        ("prep", make_lr_preprocessor(FEATURES)),
        ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=5000,
                                   random_state=SEED)),
    ])


LGBM_FIXED = dict(
    objective="binary",
    # Track ONLY AUC on the validation set. Otherwise LightGBM also tracks the
    # default binary log-loss, and early stopping fires as soon as ANY metric
    # stops improving. With scale_pos_weight ~ 99 the (unweighted) validation
    # log-loss gets worse from round 2 because predicted probabilities are
    # pushed upward, which stopped training after a single tree.
    metric="auc",
    learning_rate=0.05,
    n_estimators=3000,          # upper bound; early stopping picks the real number
    subsample=0.8, subsample_freq=1,   # row bagging -> less overfitting
    colsample_bytree=0.8,              # feature bagging
    reg_lambda=1.0,
    random_state=SEED,
    deterministic=True, force_row_wise=True,   # reproducible results
    verbose=-1,
)


def make_lgbm(num_leaves: int, min_child_samples: int, scale_pos_weight: float, **kw) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(num_leaves=num_leaves, min_child_samples=min_child_samples,
                              scale_pos_weight=scale_pos_weight, **{**LGBM_FIXED, **kw})


def make_rf(min_samples_leaf: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=min_samples_leaf,
        max_samples=0.25,                  # each tree sees 25% of rows: faster, more diverse trees
        class_weight="balanced_subsample",  # re-weight classes inside each bootstrap sample
        n_jobs=-1,
        random_state=SEED,
    )


def fit_and_score(model, X, y, early_stop: bool = False) -> tuple[object, dict]:
    """Fit on (X, y), score on the validation month, and time the fit."""
    t0 = time.perf_counter()
    if early_stop:   # LightGBM: stop when validation AUC has not improved for 100 rounds
        model.fit(X, y, eval_X=X_va, eval_y=y_va,
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        model.fit(X, y)
    fit_s = time.perf_counter() - t0
    scores = model.predict_proba(X_va)[:, 1]
    out = score_all(y_va, scores)
    out["fit_seconds"] = round(fit_s, 1)
    if early_stop:
        out["best_iteration"] = int(model.best_iteration_)
    return model, out


def best_row(tbl: pd.DataFrame) -> pd.Series:
    return tbl.sort_values(["recall_at_5fpr", "pr_auc"], ascending=False).iloc[0]


fmt = {"recall_at_5fpr": "{:.4f}", "roc_auc": "{:.4f}", "pr_auc": "{:.4f}",
       "threshold_at_5fpr": "{:.4f}", "achieved_fpr": "{:.4f}"}


def show(tbl: pd.DataFrame) -> None:
    print(tbl.to_string(index=False, formatters={k: v.format for k, v in fmt.items() if k in tbl}))


# ==========================================================================
# 1. Logistic regression: tune the regularisation strength C
# ==========================================================================
section("1. Logistic regression - tune C (smaller C = stronger L2 penalty)")
# scikit-learn minimises  C * sum(per-row loss) + 0.5 * ||w||^2.  The loss is a
# SUM over ~676k rows, so the penalty only matters for very small C; the grid
# therefore reaches down to 1e-6 to cover strong through negligible regularisation.
rows = []
for C in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1.0]:
    _, m = fit_and_score(make_lr(C), X_tr, y_tr)
    rows.append({"C": C, **m})
    print(f"  C={C:<6} recall@5%FPR={m['recall_at_5fpr']:.4f}  ROC-AUC={m['roc_auc']:.4f}  "
          f"PR-AUC={m['pr_auc']:.4f}  ({m['fit_seconds']}s)", flush=True)
lr_tune = pd.DataFrame(rows)
lr_tune.to_csv(RESULTS_DIR / "tuning_logistic_regression.csv", index=False)
LR_BEST = {"C": float(best_row(lr_tune)["C"])}
print(f"Best LR: {LR_BEST}")

# ==========================================================================
# 2. LightGBM: tune tree size and minimum leaf size
# ==========================================================================
section("2. LightGBM - tune num_leaves x min_child_samples (early stopping on val AUC)")
rows = []
for num_leaves in [15, 31, 63]:
    for mcs in [100, 500]:
        _, m = fit_and_score(make_lgbm(num_leaves, mcs, NEG_POS), X_tr, y_tr, early_stop=True)
        rows.append({"num_leaves": num_leaves, "min_child_samples": mcs, **m})
        print(f"  leaves={num_leaves:<3} min_child={mcs:<4} recall@5%FPR={m['recall_at_5fpr']:.4f}  "
              f"ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  "
              f"trees={m['best_iteration']}  ({m['fit_seconds']}s)", flush=True)
lgb_tune = pd.DataFrame(rows)
lgb_tune.to_csv(RESULTS_DIR / "tuning_lightgbm.csv", index=False)
b = best_row(lgb_tune)
LGB_BEST = {"num_leaves": int(b.num_leaves), "min_child_samples": int(b.min_child_samples),
            "n_estimators": int(b.best_iteration)}
print(f"Best LightGBM: {LGB_BEST}")

# ==========================================================================
# 3. Random forest: tune minimum leaf size
# ==========================================================================
section("3. Random forest - tune min_samples_leaf")
rows = []
for msl in [10, 50, 200]:
    _, m = fit_and_score(make_rf(msl), X_tr, y_tr)
    rows.append({"min_samples_leaf": msl, **m})
    print(f"  min_samples_leaf={msl:<4} recall@5%FPR={m['recall_at_5fpr']:.4f}  "
          f"ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  ({m['fit_seconds']}s)", flush=True)
rf_tune = pd.DataFrame(rows)
rf_tune.to_csv(RESULTS_DIR / "tuning_random_forest.csv", index=False)
RF_BEST = {"min_samples_leaf": int(best_row(rf_tune)["min_samples_leaf"])}
print(f"Best random forest: {RF_BEST}")

# ==========================================================================
# 4. Imbalance handling: none vs class weights vs random undersampling
# ==========================================================================
section("4. Imbalance strategies (best LR and LightGBM settings, scored on val)")
X_us, y_us = undersample(X_tr, y_tr, neg_per_pos=1.0)
print(f"Undersampled train: {len(y_us):,} rows ({y_us.mean():.0%} fraud) "
      f"from {len(y_tr):,} - {1 - len(y_us) / len(y_tr):.1%} of legit rows discarded")

lgb_cfg = dict(num_leaves=LGB_BEST["num_leaves"], min_child_samples=LGB_BEST["min_child_samples"])
experiments = {
    ("Logistic regression", "none"): (lambda: make_lr(LR_BEST["C"], class_weight=None), X_tr, y_tr, False),
    ("Logistic regression", "class weights"): (lambda: make_lr(LR_BEST["C"]), X_tr, y_tr, False),
    ("Logistic regression", "undersample 1:1"): (lambda: make_lr(LR_BEST["C"], class_weight=None), X_us, y_us, False),
    ("LightGBM", "none"): (lambda: make_lgbm(**lgb_cfg, scale_pos_weight=1.0), X_tr, y_tr, True),
    ("LightGBM", "class weights"): (lambda: make_lgbm(**lgb_cfg, scale_pos_weight=NEG_POS), X_tr, y_tr, True),
    # min_child_samples is capped for the small undersampled set (~13k rows).
    ("LightGBM", "undersample 1:1"): (lambda: make_lgbm(LGB_BEST["num_leaves"], 50, 1.0), X_us, y_us, True),
}
rows = []
for (model_name, strategy), (factory, X, y, es) in experiments.items():
    _, m = fit_and_score(factory(), X, y, early_stop=es)
    rows.append({"model": model_name, "strategy": strategy, "train_rows": len(y), **m})
    print(f"  {model_name:<20} {strategy:<16} recall@5%FPR={m['recall_at_5fpr']:.4f}  "
          f"ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  ({m['fit_seconds']}s)", flush=True)
imb = pd.DataFrame(rows)
imb.to_csv(RESULTS_DIR / "imbalance_comparison.csv", index=False)

# ==========================================================================
# 5. Validation summary + figures
# ==========================================================================
section("5. Validation summary (best configuration of each model, class weights)")
summary = pd.DataFrame([
    {"model": "Logistic regression", "params": json.dumps(LR_BEST), **best_row(lr_tune).drop("C").to_dict()},
    {"model": "LightGBM", "params": json.dumps(LGB_BEST),
     **best_row(lgb_tune).drop(["num_leaves", "min_child_samples"]).to_dict()},
    {"model": "Random forest", "params": json.dumps(RF_BEST),
     **best_row(rf_tune).drop("min_samples_leaf").to_dict()},
])
summary.to_csv(RESULTS_DIR / "validation_summary.csv", index=False)
show(summary[["model", "params", "recall_at_5fpr", "roc_auc", "pr_auc", "fit_seconds"]])

MODEL_COLOR = {"Logistic regression": SERIES[0], "LightGBM": SERIES[2], "Random forest": SERIES[6]}

# Sampling noise: recall is a proportion over the validation frauds, so its
# standard error is sqrt(r(1-r)/n_fraud). Differences smaller than ~1 SE are
# not meaningful, which matters when reading the tuning results.
N_POS_VAL = int(y_va.sum())


def recall_se(r):
    return np.sqrt(np.asarray(r) * (1 - np.asarray(r)) / N_POS_VAL)


SE_TYPICAL = float(recall_se(summary["recall_at_5fpr"]).mean())
print(f"\nStandard error of validation recall (n = {N_POS_VAL:,} frauds): about +/-{SE_TYPICAL:.3f}")

# Tuning results: one panel per model, shared y-axis so models are comparable.
# Point plots (not bars) because the y-axis does not start at zero.
point = dict(marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2,
             capsize=3, elinewidth=1.2)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)

ax = axes[0]
ax.errorbar(lr_tune["C"], lr_tune["recall_at_5fpr"], yerr=recall_se(lr_tune["recall_at_5fpr"]),
            color=MODEL_COLOR["Logistic regression"], **point)
ax.set_xscale("log")
ax.set_xlabel("C (inverse regularisation strength, log scale)")
ax.set_ylabel("Validation recall at 5% FPR")
ax.set_title("Logistic regression")

ax = axes[1]
leaves = sorted(lgb_tune.num_leaves.unique())
for i, (mcs, col) in enumerate(zip(sorted(lgb_tune.min_child_samples.unique()),
                                   [NEUTRAL, MODEL_COLOR["LightGBM"]])):
    vals = lgb_tune[lgb_tune.min_child_samples == mcs].set_index("num_leaves").loc[leaves, "recall_at_5fpr"]
    xpos = np.arange(len(leaves)) + (i - 0.5) * 0.12      # small dodge so error bars don't overlap
    ax.errorbar(xpos, vals, yerr=recall_se(vals), color=col, label=f"min_child_samples = {mcs}", **point)
ax.set_xticks(np.arange(len(leaves)), [str(n) for n in leaves])
ax.set_xlim(-0.5, len(leaves) - 0.5)
ax.set_xlabel("num_leaves")
ax.set_title("LightGBM")
ax.legend(loc="lower right")

ax = axes[2]
xpos = np.arange(len(rf_tune))
ax.errorbar(xpos, rf_tune["recall_at_5fpr"], yerr=recall_se(rf_tune["recall_at_5fpr"]),
            color=MODEL_COLOR["Random forest"], **point)
ax.set_xticks(xpos, [str(v) for v in rf_tune.min_samples_leaf])
ax.set_xlim(-0.5, len(rf_tune) - 0.5)
ax.set_xlabel("min_samples_leaf")
ax.set_title("Random forest")

lo = min(lr_tune.recall_at_5fpr.min(), lgb_tune.recall_at_5fpr.min(), rf_tune.recall_at_5fpr.min())
hi = max(lgb_tune.recall_at_5fpr.max(), rf_tune.recall_at_5fpr.max(), lr_tune.recall_at_5fpr.max())
axes[0].set_ylim(lo - 0.04, hi + 0.04)
for ax, tbl in zip(axes, [lr_tune, lgb_tune, rf_tune]):
    ax.axhline(tbl.recall_at_5fpr.max(), color=TEXT_2, ls=":", lw=1)
fig.suptitle("Hyper-parameter tuning on the validation month "
             "(error bars = +/-1 standard error; dotted line = best per model)", y=1.02)
fig.tight_layout()
save(fig, "model_tuning_validation")

# Imbalance comparison: one panel per metric (no shared scale across metrics).
STRAT_COLOR = {"none": NEUTRAL, "class weights": SERIES[0], "undersample 1:1": SERIES[3]}
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
models = ["Logistic regression", "LightGBM"]
x = np.arange(len(models))
for ax, (metric, label) in zip(axes, [("recall_at_5fpr", "Recall at 5% FPR"),
                                      ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]):
    for i, (strat, col) in enumerate(STRAT_COLOR.items()):
        vals = imb[imb.strategy == strat].set_index("model").loc[models, metric]
        bars = ax.bar(x + (i - 1) * 0.27, vals, 0.25, color=col, label=strat)
        for bx, v in zip(bars, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7, color=TEXT_2)
    ax.set_xticks(x, models)
    ax.set_title(label)
    ax.set_ylim(0, imb[metric].max() * 1.15)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Validation score")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
           title="Imbalance handling", title_fontsize=9)
fig.suptitle("Class weights vs random undersampling (validation month)", y=1.10)
fig.tight_layout(rect=(0, 0, 1, 0.9))
save(fig, "model_imbalance_comparison")

# ==========================================================================
# 6. Refit final models on months 0-5 and save
# ==========================================================================
section("6. Refit final models on train + validation (months 0-5)")
# The validation month is the most recent data before the test period, so it
# is folded back in for the final fit. LightGBM uses the tree count found by
# early stopping (no early stopping now - there is no held-out data left).
X_full = pd.concat([X_tr, X_va], ignore_index=True)
y_full = pd.concat([y_tr, y_va], ignore_index=True)
neg_pos_full = float((y_full == 0).sum() / (y_full == 1).sum())

final = {
    "logistic_regression": make_lr(LR_BEST["C"]),
    "lightgbm": make_lgbm(LGB_BEST["num_leaves"], LGB_BEST["min_child_samples"], neg_pos_full,
                          n_estimators=LGB_BEST["n_estimators"]),
    "random_forest": make_rf(RF_BEST["min_samples_leaf"]),
}
for name, model in final.items():
    t0 = time.perf_counter()
    model.fit(X_full, y_full)
    joblib.dump(model, MODEL_DIR / f"{name}.joblib")
    print(f"  {name:<20} fitted on {len(y_full):,} rows in {time.perf_counter() - t0:.1f}s "
          f"-> models/{name}.joblib", flush=True)

params = {
    "seed": SEED,
    "selection_metric": "validation recall at 5% FPR (tie-break PR-AUC)",
    "logistic_regression": {**LR_BEST, "class_weight": "balanced", "max_iter": 5000,
                            "preprocessing": "median impute + StandardScaler (fit on train)"},
    "lightgbm": {**{k: v for k, v in LGBM_FIXED.items() if k != "n_estimators"}, **LGB_BEST,
                 "scale_pos_weight": round(neg_pos_full, 2)},
    "random_forest": {**RF_BEST, "n_estimators": 300, "max_features": "sqrt",
                      "max_samples": 0.25, "class_weight": "balanced_subsample"},
}
(RESULTS_DIR / "final_model_params.json").write_text(json.dumps(params, indent=2))
print("Saved results/final_model_params.json")

# ==========================================================================
# 7. Written summary
# ==========================================================================
section("7. Summary")
imb_p = imb.pivot(index="model", columns="strategy", values="recall_at_5fpr")
lr_s, lgb_s, rf_s = (summary.set_index("model").loc[m] for m in
                     ["Logistic regression", "LightGBM", "Random forest"])
lgb_spread = lgb_tune.recall_at_5fpr.max() - lgb_tune.recall_at_5fpr.min()

lines = [
    "# Models summary (validation month 5; models trained on months 0-4)",
    "",
    "## Why these models",
    "",
    "- **Logistic regression** (`class_weight=\"balanced\"`): interpretable linear baseline. "
    "Each coefficient is the change in log-odds of fraud per +1 SD of a feature. It is fast and "
    "the reference any complex model must beat.",
    "- **LightGBM** (`scale_pos_weight` = legit/fraud ratio): gradient-boosted trees capture "
    "non-linear effects and interactions (EDA showed weak linear signal but clear non-linear "
    "patterns, e.g. fraud rate vs age, credit_risk_score), handle NaN natively and need no scaling. "
    "It is the strongest baseline in the BAF paper.",
    "- **Random forest** (`class_weight=\"balanced_subsample\"`): also tree-based but built by "
    "averaging independent trees instead of boosting, which shows whether gains come from trees in "
    "general or from boosting specifically.",
    "",
    "## Validation results (best setting per model, class weights)",
    "",
    "| Model | Best setting | Recall @ 5% FPR | ROC-AUC | PR-AUC | Fit time |",
    "|---|---|---:|---:|---:|---:|",
    *[f"| {m} | `{r.params}` | {r.recall_at_5fpr:.3f} | {r.roc_auc:.3f} | {r.pr_auc:.3f} | {r.fit_seconds:.0f}s |"
      for m, r in summary.set_index("model").iterrows()],
    "",
    f"Fraud base rate in the validation month is {y_va.mean():.2%}, so a random ranking would have "
    f"PR-AUC of about {y_va.mean():.3f} and recall at 5% FPR of 0.05. With {N_POS_VAL:,} validation frauds, "
    f"recall has a standard error of about +/-{SE_TYPICAL:.3f}; differences smaller than that are noise.",
    "",
    "## Observations",
    "",
    f"- **LightGBM is best** on every metric (recall {lgb_s.recall_at_5fpr:.3f} vs "
    f"{lr_s.recall_at_5fpr:.3f} for LR), but the margin over LR is modest "
    f"(+{lgb_s.recall_at_5fpr - lr_s.recall_at_5fpr:.3f} recall, about "
    f"{(lgb_s.recall_at_5fpr - lr_s.recall_at_5fpr) / SE_TYPICAL:.1f} SE). The PR-AUC gap is larger "
    f"({lgb_s.pr_auc:.3f} vs {lr_s.pr_auc:.3f}), i.e. LightGBM ranks the very top of the list better.",
    f"- **Random forest does not beat logistic regression** (recall {rf_s.recall_at_5fpr:.3f}). "
    "Boosting, not just 'using trees', is what adds value here. RF did best with the smallest leaves "
    f"tried (min_samples_leaf={RF_BEST['min_samples_leaf']}), so deeper trees or more of them might "
    "help a little, but RF was a secondary comparison and was not tuned further.",
    f"- **LightGBM is insensitive to tree size:** all six settings fall within {lgb_spread:.3f} recall "
    "of each other (within ~1 SE), so the choice of num_leaves/min_child_samples barely matters; "
    "the signal is limited by the features, not by model capacity.",
    f"- **LR regularisation only matters when it is extreme:** C <= 1e-5 hurts (recall "
    f"{lr_tune.set_index('C').loc[1e-6, 'recall_at_5fpr']:.3f} at C=1e-6); from C=1e-4 upward the "
    "results are flat. With ~676k rows and 54 features there is little over-fitting to prevent.",
    "",
    "## Imbalance handling (recall @ 5% FPR on validation)",
    "",
    "| Model | none | class weights | undersample 1:1 |",
    "|---|---:|---:|---:|",
    *[f"| {m} | {imb_p.loc[m, 'none']:.3f} | {imb_p.loc[m, 'class weights']:.3f} | "
      f"{imb_p.loc[m, 'undersample 1:1']:.3f} |" for m in ["Logistic regression", "LightGBM"]],
    "",
    f"- For **logistic regression, class weights help** (+{imb_p.loc['Logistic regression', 'class weights'] - imb_p.loc['Logistic regression', 'none']:.3f} "
    "recall over no handling): without them the fit is dominated by the 99% legit rows.",
    "- For **LightGBM the three strategies are within noise** of each other. Recall at a fixed FPR "
    "depends only on how applications are *ranked*, and re-weighting mainly shifts predicted "
    "probabilities rather than the ranking. No handling was marginally best on validation.",
    f"- **Undersampling discards {1 - len(y_us) / len(y_tr):.0%} of the legit rows** yet nearly "
    "matches the full-data models - most of the useful information is in the fraud rows. It trains "
    "much faster, but throws away data for no gain in accuracy. Both undersampling and class weights "
    "inflate the predicted fraud probabilities (the model effectively sees ~50% fraud instead of ~1%), "
    "so scores should be read as rankings, not as calibrated probabilities.",
    "- **Final models use class weights**, as planned: it is the clear winner for LR, and for "
    "LightGBM the difference from no weighting is below the noise level.",
    "",
    "## Pitfall found and fixed",
    "",
    "The first LightGBM run with `scale_pos_weight` stopped after 1 tree. LightGBM's early stopping "
    "watches *every* tracked metric, and the default binary log-loss (unweighted on the validation "
    "set) gets worse as soon as class weights push probabilities upward. Tracking only AUC "
    "(`metric=\"auc\"`) fixed it. Lesson: with re-weighted classes, early-stop on a ranking metric.",
    "",
    "## Final models",
    "",
    f"Each chosen configuration was refit on months 0-5 ({len(y_full):,} rows) and saved to `models/`. "
    f"LightGBM uses the {LGB_BEST['n_estimators']} trees found by early stopping. Full settings: "
    "`final_model_params.json`. Months 6-7 have not been used yet.",
]
text = "\n".join(lines) + "\n"
(RESULTS_DIR / "models_summary.md").write_text(text)
print(text)
print("Saved results/models_summary.md")
