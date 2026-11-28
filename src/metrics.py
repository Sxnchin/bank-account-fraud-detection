"""
Evaluation metrics shared by 03_models.py and 04_evaluate.py.

Primary metric: recall (true-positive rate) at a 5% false-positive rate,
the headline metric of the BAF paper (Jesus et al., NeurIPS 2022). It answers:
"If the bank can afford to wrongly flag 5% of legitimate applicants for review,
what share of fraudsters does the model catch?"
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from config import TARGET_FPR


def threshold_at_fpr(y_true, scores, target_fpr: float = TARGET_FPR) -> tuple[float, float, float]:
    """
    Find the score threshold whose false-positive rate is as close as possible
    to `target_fpr` without exceeding it.

    Returns (threshold, tpr, fpr) for the rule "flag if score >= threshold".
    """
    fpr, tpr, thr = roc_curve(y_true, scores)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1   # last point with fpr <= target
    return float(thr[idx]), float(tpr[idx]), float(fpr[idx])


def recall_at_fpr(y_true, scores, target_fpr: float = TARGET_FPR) -> float:
    return threshold_at_fpr(y_true, scores, target_fpr)[1]


def score_all(y_true, scores, target_fpr: float = TARGET_FPR) -> dict:
    """All ranking metrics used in the project, for one set of predictions."""
    thr, tpr, fpr = threshold_at_fpr(y_true, scores, target_fpr)
    return {
        "recall_at_5fpr": tpr,
        "threshold_at_5fpr": thr,
        "achieved_fpr": fpr,
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),   # average precision
    }
