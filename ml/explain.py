"""Explainability module: global feature importance, coefficients, and SHAP local explanations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.config import ALL_MODEL_FEATURES, FEATURE_LABELS


def extract_global_importance(
    model_pipeline: Pipeline,
    model_name: str,
) -> list[dict[str, Any]]:
    """Extract sorted global feature importance from Logistic Regression or Random Forest."""
    estimator = model_pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        raw_values = estimator.feature_importances_
        metric_name = "Gini Importance"
        items = [
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "importance": round(float(val), 6),
                "signed_value": round(float(val), 6),
                "metric": metric_name,
            }
            for feat, val in zip(ALL_MODEL_FEATURES, raw_values)
        ]
        items.sort(key=lambda x: x["importance"], reverse=True)
        return items

    if hasattr(estimator, "coef_"):
        coefs = estimator.coef_.ravel()
        metric_name = "Standardized Coefficient"
        items = [
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "importance": round(float(abs(val)), 6),
                "signed_value": round(float(val), 6),
                "metric": metric_name,
            }
            for feat, val in zip(ALL_MODEL_FEATURES, coefs)
        ]
        items.sort(key=lambda x: x["importance"], reverse=True)
        return items

    return []


def explain_single_prediction(
    model_pipeline: Pipeline,
    input_df: pd.DataFrame,
    top_n: int = 8,
) -> dict[str, Any]:
    """Explain an individual borrower prediction using SHAP (with deterministic fallback).

    IMPORTANT: Contributions indicate how the model associates feature values with
    predicted default risk — they are NOT causal explanations.
    """
    preprocessor = model_pipeline.named_steps["preprocessor"]
    estimator = model_pipeline.named_steps["model"]

    transformed = preprocessor.transform(input_df)
    if isinstance(transformed, pd.DataFrame):
        X_row = transformed.to_numpy(dtype=float)
    else:
        X_row = np.asarray(transformed, dtype=float)

    engineered_df = preprocessor.named_steps["feature_engineering"].transform(input_df)
    raw_feature_vals = engineered_df.iloc[0].to_dict()

    method_used = "SHAP TreeExplainer"
    base_value = 0.0
    contributions: np.ndarray

    try:
        import shap

        if hasattr(estimator, "estimators_"):
            explainer = shap.TreeExplainer(estimator)
            shap_vals = explainer.shap_values(X_row)
            # Handle binary output shapes across SHAP versions
            if isinstance(shap_vals, list):
                contributions = np.asarray(shap_vals[1][0], dtype=float)
                base_val_raw = explainer.expected_value
                base_value = float(base_val_raw[1]) if isinstance(base_val_raw, (list, np.ndarray)) else float(base_val_raw)
            else:
                arr = np.asarray(shap_vals, dtype=float)
                if arr.ndim == 3:
                    # Shape: (n_samples, n_features, n_classes)
                    contributions = arr[0, :, 1]
                    base_val_raw = explainer.expected_value
                    base_value = float(base_val_raw[1]) if np.ndim(base_val_raw) > 0 else float(base_val_raw)
                else:
                    contributions = arr[0]
                    base_val_raw = explainer.expected_value
                    base_value = float(base_val_raw[0]) if np.ndim(base_val_raw) > 0 else float(base_val_raw)
            method_used = "SHAP TreeExplainer"
        elif hasattr(estimator, "coef_"):
            # Exact log-odds contribution relative to standardized mean (0)
            coefs = estimator.coef_.ravel()
            contributions = coefs * X_row[0]
            base_value = float(estimator.intercept_[0])
            method_used = "Exact Logistic Regression Log-Odds Contribution"
        else:
            raise RuntimeError("Unsupported estimator for SHAP.")
    except Exception:
        # Clean documented fallback: coefficient*x or importance-weighted signed deviation
        if hasattr(estimator, "coef_"):
            contributions = estimator.coef_.ravel() * X_row[0]
            base_value = float(estimator.intercept_[0])
            method_used = "Logistic Coefficient Contribution (Fallback)"
        else:
            importances = np.asarray(getattr(estimator, "feature_importances_", np.ones(len(ALL_MODEL_FEATURES))))
            contributions = importances * np.sign(X_row[0])
            base_value = 0.0
            method_used = "Feature Importance Fallback"

    factors = []
    for idx, feat in enumerate(ALL_MODEL_FEATURES):
        contrib = float(contributions[idx])
        factors.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "feature_value": round(float(raw_feature_vals.get(feat, 0.0)), 4),
                "contribution": round(contrib, 5),
                "abs_contribution": round(abs(contrib), 5),
                "direction": "Increases Risk" if contrib > 0 else "Reduces Risk",
            }
        )

    factors.sort(key=lambda x: x["abs_contribution"], reverse=True)
    top_factors = factors[:top_n]
    risk_drivers = [f for f in top_factors if f["contribution"] > 0][:3]
    protective_drivers = [f for f in top_factors if f["contribution"] < 0][:3]

    summary_parts = []
    if risk_drivers:
        names = ", ".join(f["label"] for f in risk_drivers)
        summary_parts.append(f"Primary factors pushing predicted risk upward: {names}.")
    if protective_drivers:
        names = ", ".join(f["label"] for f in protective_drivers)
        summary_parts.append(f"Primary factors pushing predicted risk downward: {names}.")
    summary_parts.append(
        "Note: These contributions reflect statistical associations learned by the model, not causal proof."
    )

    return {
        "method": method_used,
        "base_value": round(base_value, 5),
        "top_factors": top_factors,
        "all_factors": factors,
        "summary_text": " ".join(summary_parts),
    }


def compute_shap_summary_sample(
    model_pipeline: Pipeline,
    X_sample: pd.DataFrame,
    max_samples: int = 200,
) -> dict[str, Any]:
    """Compute a lightweight SHAP summary table on a sample for the Explainable AI page."""
    sample = X_sample.iloc[:max_samples].copy()
    preprocessor = model_pipeline.named_steps["preprocessor"]
    estimator = model_pipeline.named_steps["model"]
    transformed = preprocessor.transform(sample)
    X_mat = transformed.to_numpy(dtype=float) if isinstance(transformed, pd.DataFrame) else np.asarray(transformed, dtype=float)

    mean_abs_shap: np.ndarray | None = None
    method = "SHAP"
    try:
        import shap

        if hasattr(estimator, "estimators_"):
            explainer = shap.TreeExplainer(estimator)
            vals = explainer.shap_values(X_mat)
            if isinstance(vals, list):
                arr = np.asarray(vals[1], dtype=float)
            else:
                arr = np.asarray(vals, dtype=float)
                if arr.ndim == 3:
                    arr = arr[:, :, 1]
            mean_abs_shap = np.mean(np.abs(arr), axis=0)
            method = "SHAP TreeExplainer (mean |SHAP|)"
        elif hasattr(estimator, "coef_"):
            arr = X_mat * estimator.coef_.ravel()[None, :]
            mean_abs_shap = np.mean(np.abs(arr), axis=0)
            method = "Mean |Log-Odds Contribution|"
    except Exception:
        if hasattr(estimator, "feature_importances_"):
            mean_abs_shap = np.asarray(estimator.feature_importances_, dtype=float)
            method = "Gini Feature Importance (Fallback)"
        elif hasattr(estimator, "coef_"):
            mean_abs_shap = np.abs(estimator.coef_.ravel())
            method = "Absolute Standardized Coefficient (Fallback)"

    if mean_abs_shap is None:
        return {"method": "unavailable", "features": []}

    rows = [
        {
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "mean_abs_impact": round(float(val), 6),
        }
        for feat, val in zip(ALL_MODEL_FEATURES, mean_abs_shap)
    ]
    rows.sort(key=lambda x: x["mean_abs_impact"], reverse=True)
    return {"method": method, "sample_size": int(len(sample)), "features": rows}
