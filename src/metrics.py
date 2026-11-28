"""Recall at a fixed false-positive rate (the BAF paper's main metric), plus AUCs."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from config import TARGET_FPR


def threshold_at_fpr(y_true, scores, target_fpr: float = TARGET_FPR) -> tuple[float, float, float]:
    """Return (threshold, tpr, fpr) for the highest-recall threshold with FPR <= target."""
    fpr, tpr, thr = roc_curve(y_true, scores)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    return float(thr[idx]), float(tpr[idx]), float(fpr[idx])


def recall_at_fpr(y_true, scores, target_fpr: float = TARGET_FPR) -> float:
    return threshold_at_fpr(y_true, scores, target_fpr)[1]


def score_all(y_true, scores, target_fpr: float = TARGET_FPR) -> dict:
    thr, tpr, fpr = threshold_at_fpr(y_true, scores, target_fpr)
    return {
        "recall_at_5fpr": tpr,
        "threshold_at_5fpr": thr,
        "achieved_fpr": fpr,
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
    }
