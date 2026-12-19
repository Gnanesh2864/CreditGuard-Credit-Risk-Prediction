"""Evaluation metrics, curve generators, calibration, and fairness audit utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute comprehensive binary credit-default classification metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "false_negative_rate": round(float(fn / max(fn + tp, 1)), 4),
    }


def find_optimal_f1_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_threshold: float = 0.15,
    max_threshold: float = 0.85,
) -> float:
    """Find the probability threshold maximizing F1-score on the validation set."""
    best_t = 0.50
    best_f1 = -1.0
    for t in np.linspace(min_threshold, max_threshold, 71):
        preds = (y_prob >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 2)


def derive_risk_band_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """Derive demonstration Low / Medium / High risk thresholds from validation data.

    Strategy (transparent, educational — NOT a universal banking standard):
    - `high_risk_min`: Optimal F1 threshold on the validation set (balances catching
      defaults against false alarms).
    - `low_risk_max`: Lower probability cutoff targeting ~80-90% recall capture above it
      or at least 0.18 below high_risk_min, whichever gives a clean separation band.
    """
    high_min = find_optimal_f1_threshold(y_true, y_prob)

    # Pick a lower cutoff where the low-risk bucket has substantially lower default prevalence
    candidate_lows = np.linspace(0.15, max(0.15, high_min - 0.15), 25)
    best_low = round(max(0.20, high_min - 0.22), 2)
    for t in candidate_lows:
        mask = y_prob < t
        if mask.mean() >= 0.25 and y_true[mask].mean() <= 0.13:
            best_low = round(float(t), 2)

    if best_low >= high_min - 0.10:
        best_low = round(max(0.15, high_min - 0.20), 2)

    return {
        "low_risk_max": best_low,
        "high_risk_min": high_min,
        "method": (
            f"high_risk_min ({high_min:.2f}) maximizes validation F1-score for the default class. "
            f"low_risk_max ({best_low:.2f}) is chosen from validation probabilities so the Low Risk "
            "segment captures lower observed default prevalence while preserving a meaningful Medium Risk review band."
        ),
        "disclaimer": "These are educational demonstration thresholds, NOT official banking underwriting standards.",
    }


def compute_curve_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_points: int = 120,
) -> dict[str, Any]:
    """Generate downsampled ROC, Precision-Recall, and Calibration curve points for Plotly."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_idx = np.linspace(0, len(fpr) - 1, min(n_points, len(fpr)), dtype=int)

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_idx = np.linspace(0, len(precision) - 1, min(n_points, len(precision)), dtype=int)

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")

    return {
        "roc": {
            "fpr": [round(float(x), 4) for x in fpr[roc_idx]],
            "tpr": [round(float(x), 4) for x in tpr[roc_idx]],
        },
        "pr": {
            "recall": [round(float(x), 4) for x in recall[pr_idx]],
            "precision": [round(float(x), 4) for x in precision[pr_idx]],
            "baseline": round(float(np.mean(y_true)), 4),
        },
        "calibration": {
            "mean_predicted_prob": [round(float(x), 4) for x in prob_pred],
            "fraction_of_positives": [round(float(x), 4) for x in prob_true],
        },
    }


def run_fairness_audit(
    audit_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    min_group_size: int = 50,
) -> dict[str, Any]:
    """Evaluate predictive metrics across excluded demographic groups (fairness audit).

    Sensitive attributes are NEVER used as model inputs; this audit checks whether
    proxy signals still produce performance differences across groups.
    """
    df = audit_df.copy()
    df["y_true"] = np.asarray(y_true, dtype=int)
    df["y_pred"] = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)

    # Human-readable labels for UCI codes
    group_maps = {
        "sex": {1: "Male (code 1)", 2: "Female (code 2)"},
        "education": {
            1: "Graduate School",
            2: "University",
            3: "High School",
            4: "Others",
        },
        "marriage": {1: "Married", 2: "Single", 3: "Others"},
    }

    if "age" in df.columns:
        df["age_group"] = pd.cut(
            df["age"],
            bins=[0, 29, 39, 49, 59, 120],
            labels=["<=29", "30-39", "40-49", "50-59", "60+"],
        ).astype(str)

    results: dict[str, list[dict[str, Any]]] = {}
    for col in ["sex", "education", "marriage", "age_group"]:
        if col not in df.columns:
            continue
        rows = []
        for raw_val, group in df.groupby(col, observed=True):
            n = int(len(group))
            y_t = group["y_true"].to_numpy()
            y_p = group["y_pred"].to_numpy()
            tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
            label = group_maps.get(col, {}).get(raw_val, str(raw_val))
            rows.append(
                {
                    "group": label,
                    "sample_count": n,
                    "small_sample_warning": n < min_group_size,
                    "actual_default_rate": round(float(y_t.mean()), 4),
                    "predicted_high_risk_rate": round(float(y_p.mean()), 4),
                    "recall": round(float(tp / max(tp + fn, 1)), 4),
                    "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
                    "false_negative_rate": round(float(fn / max(fn + tp, 1)), 4),
                }
            )
        results[col] = rows

    return {
        "threshold_evaluated": round(float(threshold), 4),
        "min_group_size_warning": min_group_size,
        "groups": results,
        "notes": [
            "Demographic attributes (sex, education, marriage, age) were EXCLUDED from model training.",
            "Excluding sensitive attributes does NOT guarantee fairness because financial features can act as proxies.",
            "Groups with fewer than 50 samples are flagged as statistically unstable.",
        ],
    }
