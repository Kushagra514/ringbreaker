"""Metrics for heavily imbalanced detection.

Accuracy and ROC-AUC look excellent at a ~0.1% base rate even for weak models, so the headline
metrics are:
  * PR-AUC (average precision): ranking quality where it matters, among the top scores
  * minority-class F1 at a threshold chosen on *validation* and applied unchanged to test
    (the metric the AMLworld / Multi-GNN papers report)
  * precision@k: if investigators can review k alerts, how many are real (k = #positives here)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    # precision/recall have one more entry than thresholds; the last point has no threshold
    return float(thresholds[int(np.argmax(f1[:-1]))])


def precision_at_k(y: np.ndarray, score: np.ndarray, k: int) -> float:
    if k <= 0:
        return float("nan")
    top = np.argsort(-score, kind="stable")[:k]
    return float(y[top].mean())


def evaluate(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    pred = score >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "precision_at_k": precision_at_k(y, score, int(y.sum())),
        "alerts": int(pred.sum()),
        "positives": int(y.sum()),
        "n": int(len(y)),
        "threshold": float(threshold),
    }
