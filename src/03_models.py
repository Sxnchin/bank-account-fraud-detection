"""Tune and train the three models, then save the final versions.

- Logistic regression: interpretable linear baseline.
- LightGBM: boosted trees, picks up non-linear effects and interactions,
  handles NaN natively. It's also the model the BAF paper benchmarks.
- Random forest: trees without boosting, to see whether boosting itself helps.

Settings are picked on the validation month (5) using recall at 5% FPR. The
test months are not touched here. Final models are refit on months 0-5.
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
warnings.filterwarnings("error", category=ConvergenceWarning)


def header(title: str) -> None:
    print(f"\n== {title} ==", flush=True)


FEATURES = json.loads((DATA_DIR / "features.json").read_text())["features"]
train = pd.read_parquet(DATA_DIR / "train.parquet")
val = pd.read_parquet(DATA_DIR / "val.parquet")
X_tr, y_tr = train[FEATURES], train[TARGET]
X_va, y_va = val[FEATURES], val[TARGET]
NEG_POS = float((y_tr == 0).sum() / (y_tr == 1).sum())
print(f"train {X_tr.shape}, {y_tr.mean():.3%} fraud | val {X_va.shape}, {y_va.mean():.3%} fraud")
print(f"legit:fraud = {NEG_POS:.1f}")


def undersample(X: pd.DataFrame, y: pd.Series, neg_per_pos: float = 1.0, seed: int = SEED):
    """All fraud rows plus a random sample of legit rows."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y.values == 1)
    neg_idx = np.flatnonzero(y.values == 0)
    keep_neg = rng.choice(neg_idx, size=int(len(pos_idx) * neg_per_pos), replace=False)
    idx = np.sort(np.concatenate([pos_idx, keep_neg]))
    return X.iloc[idx], y.iloc[idx]


def make_lr(C: float, class_weight="balanced") -> Pipeline:
    return Pipeline([
        ("prep", make_lr_preprocessor(FEATURES)),
        ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=5000,
                                   random_state=SEED)),
    ])


LGBM_FIXED = dict(
    objective="binary",
    # Only track AUC. With the default log-loss also tracked, early stopping
    # quit after one tree: scale_pos_weight pushes probabilities up, so the
    # unweighted validation log-loss gets worse immediately.
    metric="auc",
    learning_rate=0.05,
    n_estimators=3000,  # early stopping picks the actual number
    subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=SEED,
    deterministic=True, force_row_wise=True,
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
        max_samples=0.25,  # each tree sees a quarter of the rows; much faster on 676k rows
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )


def fit_and_score(model, X, y, early_stop: bool = False) -> tuple[object, dict]:
    t0 = time.perf_counter()
    if early_stop:
        model.fit(X, y, eval_X=X_va, eval_y=y_va,
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        model.fit(X, y)
    fit_s = time.perf_counter() - t0
    out = score_all(y_va, model.predict_proba(X_va)[:, 1])
    out["fit_seconds"] = round(fit_s, 1)
    if early_stop:
        out["best_iteration"] = int(model.best_iteration_)
    return model, out


def best_row(tbl: pd.DataFrame) -> pd.Series:
    return tbl.sort_values(["recall_at_5fpr", "pr_auc"], ascending=False).iloc[0]


def report(label: str, m: dict) -> None:
    extra = f"  trees={m['best_iteration']}" if "best_iteration" in m else ""
    print(f"{label:<36} recall@5%FPR={m['recall_at_5fpr']:.4f}  ROC-AUC={m['roc_auc']:.4f}  "
          f"PR-AUC={m['pr_auc']:.4f}{extra}  ({m['fit_seconds']}s)", flush=True)


# --- Logistic regression --------------------------------------------------
# sklearn's loss is C * (sum over rows) + 0.5 * ||w||^2, and with ~676k rows
# the penalty only bites at very small C, hence the grid going down to 1e-6.
header("Logistic regression: C")
rows = []
for C in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1.0]:
    _, m = fit_and_score(make_lr(C), X_tr, y_tr)
    rows.append({"C": C, **m})
    report(f"C={C:g}", m)
lr_tune = pd.DataFrame(rows)
lr_tune.to_csv(RESULTS_DIR / "tuning_logistic_regression.csv", index=False)
LR_BEST = {"C": float(best_row(lr_tune)["C"])}
print(f"best: {LR_BEST}")

# --- LightGBM -------------------------------------------------------------
header("LightGBM: num_leaves x min_child_samples")
rows = []
for num_leaves in [15, 31, 63]:
    for mcs in [100, 500]:
        _, m = fit_and_score(make_lgbm(num_leaves, mcs, NEG_POS), X_tr, y_tr, early_stop=True)
        rows.append({"num_leaves": num_leaves, "min_child_samples": mcs, **m})
        report(f"leaves={num_leaves} min_child={mcs}", m)
lgb_tune = pd.DataFrame(rows)
lgb_tune.to_csv(RESULTS_DIR / "tuning_lightgbm.csv", index=False)
b = best_row(lgb_tune)
LGB_BEST = {"num_leaves": int(b.num_leaves), "min_child_samples": int(b.min_child_samples),
            "n_estimators": int(b.best_iteration)}
print(f"best: {LGB_BEST}")

# --- Random forest --------------------------------------------------------
header("Random forest: min_samples_leaf")
rows = []
for msl in [10, 50, 200]:
    _, m = fit_and_score(make_rf(msl), X_tr, y_tr)
    rows.append({"min_samples_leaf": msl, **m})
    report(f"min_samples_leaf={msl}", m)
rf_tune = pd.DataFrame(rows)
rf_tune.to_csv(RESULTS_DIR / "tuning_random_forest.csv", index=False)
RF_BEST = {"min_samples_leaf": int(best_row(rf_tune)["min_samples_leaf"])}
print(f"best: {RF_BEST}")

# --- Class imbalance: nothing vs class weights vs undersampling -----------
header("Imbalance handling")
X_us, y_us = undersample(X_tr, y_tr, neg_per_pos=1.0)
print(f"undersampled: {len(y_us):,} rows, {y_us.mean():.0%} fraud "
      f"({1 - len(y_us) / len(y_tr):.1%} of rows discarded)")

lgb_cfg = dict(num_leaves=LGB_BEST["num_leaves"], min_child_samples=LGB_BEST["min_child_samples"])
experiments = {
    ("Logistic regression", "none"): (lambda: make_lr(LR_BEST["C"], class_weight=None), X_tr, y_tr, False),
    ("Logistic regression", "class weights"): (lambda: make_lr(LR_BEST["C"]), X_tr, y_tr, False),
    ("Logistic regression", "undersample 1:1"): (lambda: make_lr(LR_BEST["C"], class_weight=None), X_us, y_us, False),
    ("LightGBM", "none"): (lambda: make_lgbm(**lgb_cfg, scale_pos_weight=1.0), X_tr, y_tr, True),
    ("LightGBM", "class weights"): (lambda: make_lgbm(**lgb_cfg, scale_pos_weight=NEG_POS), X_tr, y_tr, True),
    # smaller min_child_samples since the undersampled set is only ~13k rows
    ("LightGBM", "undersample 1:1"): (lambda: make_lgbm(LGB_BEST["num_leaves"], 50, 1.0), X_us, y_us, True),
}
rows = []
for (model_name, strategy), (factory, X, y, es) in experiments.items():
    _, m = fit_and_score(factory(), X, y, early_stop=es)
    rows.append({"model": model_name, "strategy": strategy, "train_rows": len(y), **m})
    report(f"{model_name}, {strategy}", m)
imb = pd.DataFrame(rows)
imb.to_csv(RESULTS_DIR / "imbalance_comparison.csv", index=False)

# --- Validation summary and figures ---------------------------------------
header("Best of each model (validation)")
summary = pd.DataFrame([
    {"model": "Logistic regression", "params": json.dumps(LR_BEST), **best_row(lr_tune).drop("C").to_dict()},
    {"model": "LightGBM", "params": json.dumps(LGB_BEST),
     **best_row(lgb_tune).drop(["num_leaves", "min_child_samples"]).to_dict()},
    {"model": "Random forest", "params": json.dumps(RF_BEST),
     **best_row(rf_tune).drop("min_samples_leaf").to_dict()},
])
summary.to_csv(RESULTS_DIR / "validation_summary.csv", index=False)
print(summary[["model", "params", "recall_at_5fpr", "roc_auc", "pr_auc", "fit_seconds"]]
      .to_string(index=False, float_format="{:.4f}".format))

# Only ~1,400 frauds in the validation month, so recall itself is noisy:
# SE = sqrt(r(1-r)/n). Gaps smaller than that aren't real differences.
N_POS_VAL = int(y_va.sum())


def recall_se(r):
    return np.sqrt(np.asarray(r) * (1 - np.asarray(r)) / N_POS_VAL)


print(f"standard error of validation recall: ~{float(recall_se(summary['recall_at_5fpr']).mean()):.3f}")

MODEL_COLOR = {"Logistic regression": SERIES[0], "LightGBM": SERIES[2], "Random forest": SERIES[6]}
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
    xpos = np.arange(len(leaves)) + (i - 0.5) * 0.12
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

# --- Final models on months 0-5 -------------------------------------------
# No held-out month is left, so LightGBM reuses the tree count from early stopping.
header("Refit on months 0-5")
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
    print(f"{name:<20} {len(y_full):,} rows, {time.perf_counter() - t0:.1f}s -> models/{name}.joblib",
          flush=True)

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
