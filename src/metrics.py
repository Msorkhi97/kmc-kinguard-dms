"""
KMC DMS-02 Evaluation Metrics Module
Implements all 12 official competition evaluation metrics + calibration (Brier, ECE)
+ Selective Prediction Risk-Coverage (AURC) + per-driver LODO aggregation.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    y_soft_true: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute core classification, safety (Drowsy Recall, FAR), and probability quality metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    recalls = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    precisions = precision_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    f1s = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)

    drowsy_recall = float(recalls[1])
    drowsy_precision = float(precisions[1])
    drowsy_f1 = float(f1s[1])

    # Drowsy False Alarm Rate: FP_drowsy / (TN_drowsy + FP_drowsy)
    non_drowsy = y_true != 1
    drowsy_far = float(np.mean(y_pred[non_drowsy] == 1)) if non_drowsy.any() else 0.0

    out = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "drowsy_recall": drowsy_recall,
        "drowsy_precision": drowsy_precision,
        "drowsy_f1": drowsy_f1,
        "drowsy_far": drowsy_far,
        "normal_f1": float(f1s[0]),
        "aggressive_f1": float(f1s[2]),
    }

    if y_prob is not None:
        # Multi-class Brier score against one-hot hard label
        oh = np.eye(3)[y_true]
        out["brier_hard"] = float(np.mean(np.sum((y_prob - oh) ** 2, axis=1)))
        try:
            out["auroc_macro"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
            out["auroc_drowsy"] = float(roc_auc_score((y_true == 1).astype(int), y_prob[:, 1]))
        except ValueError:
            out["auroc_macro"] = 0.0
            out["auroc_drowsy"] = 0.0

        # Expected Calibration Error (10 bins)
        conf = np.max(y_prob, axis=1)
        correct = (y_pred == y_true).astype(np.float64)
        bins = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for b in range(10):
            m = (conf >= bins[b]) & (conf < bins[b + 1] if b < 9 else conf <= bins[b + 1])
            if m.any():
                ece += (m.mean()) * abs(correct[m].mean() - conf[m].mean())
        out["ece"] = float(ece)

        if y_soft_true is not None:
            eps = 1e-7
            kl = np.sum(
                y_soft_true * np.log(np.clip(y_soft_true, eps, 1.0) / np.clip(y_prob, eps, 1.0)),
                axis=1,
            )
            out["soft_kl_div"] = float(np.mean(kl))
            out["soft_brier"] = float(np.mean(np.sum((y_prob - y_soft_true) ** 2, axis=1)))

    return out


def compute_lodo_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    driver_ids: np.ndarray,
    y_soft_true: Optional[np.ndarray] = None,
) -> Dict:
    """Compute overall pooled metrics + per-driver LODO metrics (mean, std, worst-driver)."""
    overall = compute_classification_metrics(y_true, y_pred, y_prob, y_soft_true)
    per_driver: Dict[str, Dict[str, float]] = {}
    for drv in sorted(np.unique(driver_ids)):
        m = driver_ids == drv
        per_driver[str(drv)] = compute_classification_metrics(
            y_true[m],
            y_pred[m],
            y_prob[m],
            y_soft_true[m] if y_soft_true is not None else None,
        )

    lodo_mean = {}
    lodo_std = {}
    for k in overall.keys():
        vals = [per_driver[d][k] for d in per_driver]
        lodo_mean[k] = float(np.mean(vals))
        lodo_std[k] = float(np.std(vals))

    worst_drv = min(per_driver.keys(), key=lambda d: per_driver[d]["macro_f1"])
    return {
        "overall": overall,
        "lodo_mean": lodo_mean,
        "lodo_std": lodo_std,
        "worst_driver": worst_drv,
        "worst_driver_macro_f1": per_driver[worst_drv]["macro_f1"],
        "per_driver": per_driver,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: np.ndarray,
    coverages: Optional[np.ndarray] = None,
) -> Dict:
    """
    Compute Selective Prediction Risk-Coverage curve & AURC (Area Under Risk-Coverage).
    Lower uncertainty = higher confidence -> retained first.
    """
    if coverages is None:
        coverages = np.linspace(0.50, 1.00, 26)
    order = np.argsort(uncertainty)  # ascending uncertainty
    errors = (y_pred[order] != y_true[order]).astype(np.float64)
    y_t_ord = y_true[order]
    y_p_ord = y_pred[order]
    n = len(errors)

    risks = []
    macro_f1s = []
    drowsy_recalls = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        risks.append(float(np.mean(errors[:k])))
        macro_f1s.append(float(f1_score(y_t_ord[:k], y_p_ord[:k], average="macro", zero_division=0)))
        rec = recall_score(y_t_ord[:k], y_p_ord[:k], labels=[0, 1, 2], average=None, zero_division=0)
        drowsy_recalls.append(float(rec[1]))

    aurc = float(np.trapezoid(risks, coverages) / (coverages[-1] - coverages[0]))
    full_risk = float(np.mean(errors))
    # Risk at 85% coverage (standard automotive selective operating point)
    idx85 = int(np.argmin(np.abs(coverages - 0.85)))
    return {
        "coverages": coverages.tolist(),
        "risks": risks,
        "macro_f1s": macro_f1s,
        "drowsy_recalls": drowsy_recalls,
        "aurc": aurc,
        "full_coverage_risk": full_risk,
        "risk_at_85_cov": risks[idx85],
        "macro_f1_at_85_cov": macro_f1s[idx85],
        "risk_reduction_at_85_pct": float(100.0 * (full_risk - risks[idx85]) / max(full_risk, 1e-9)),
    }
