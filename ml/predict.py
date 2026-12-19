"""Inference, input validation, risk classification, and batch prediction module."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.config import (
    COLUMN_RENAME_MAP,
    MODELS_DIR,
    RAW_FINANCIAL_FEATURES,
)
from ml.explain import explain_single_prediction

DEFAULT_LOW_MAX = 0.30
DEFAULT_HIGH_MIN = 0.55

# Sensible numeric bounds for single-form & CSV validation (broad enough for real data)
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "limit_bal": (1_000.0, 10_000_000.0),
    **{f"pay_{i}": (-2.0, 9.0) for i in [0, 2, 3, 4, 5, 6]},
    **{f"bill_amt{i}": (-1_000_000.0, 10_000_000.0) for i in range(1, 7)},
    **{f"pay_amt{i}": (0.0, 10_000_000.0) for i in range(1, 7)},
}


def load_model_metadata(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Load saved model metadata JSON."""
    meta_path = models_dir / "model_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {meta_path}. Run `python -m ml.train` first."
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_trained_model(model_name: str | None = None, models_dir: Path = MODELS_DIR) -> tuple[Pipeline, dict[str, Any]]:
    """Load the final selected model (or a specifically requested trained model)."""
    metadata = load_model_metadata(models_dir)
    if model_name == "Logistic Regression":
        path = models_dir / "logistic_regression.joblib"
    elif model_name == "Random Forest":
        path = models_dir / "random_forest.joblib"
    else:
        path = models_dir / "final_model.joblib"

    if not path.exists():
        raise FileNotFoundError(f"Trained model file not found at {path}. Run `python -m ml.train` first.")
    return joblib.load(path), metadata


def classify_risk(
    probability: float,
    low_risk_max: float = DEFAULT_LOW_MAX,
    high_risk_min: float = DEFAULT_HIGH_MIN,
) -> str:
    """Map predicted default probability into Low / Medium / High Risk category."""
    if probability < low_risk_max:
        return "Low Risk"
    if probability >= high_risk_min:
        return "High Risk"
    return "Medium Risk"


def validate_borrower_dict(record: dict[str, Any]) -> tuple[bool, list[str], dict[str, float]]:
    """Validate a single borrower input dictionary before sending it to the ML pipeline."""
    errors: list[str] = []
    cleaned: dict[str, float] = {}

    for col in RAW_FINANCIAL_FEATURES:
        if col not in record or record[col] is None or str(record[col]).strip() == "":
            errors.append(f"Missing required feature: {col}")
            continue
        try:
            val = float(record[col])
        except (TypeError, ValueError):
            errors.append(f"Invalid numeric value for {col}: {record[col]!r}")
            continue
        if not np.isfinite(val):
            errors.append(f"Non-finite numeric value for {col}: {record[col]!r}")
            continue
        lo, hi = FEATURE_BOUNDS[col]
        if val < lo or val > hi:
            errors.append(f"{col} value {val} is outside allowed range [{lo}, {hi}]")
            continue
        cleaned[col] = val

    return len(errors) == 0, errors, cleaned


def predict_single_borrower(
    record: dict[str, Any],
    model_pipeline: Pipeline | None = None,
    metadata: dict[str, Any] | None = None,
    low_risk_max: float | None = None,
    high_risk_min: float | None = None,
) -> dict[str, Any]:
    """Validate input, predict default probability, classify risk, and explain."""
    is_valid, errors, cleaned = validate_borrower_dict(record)
    if not is_valid:
        raise ValueError("; ".join(errors))

    if model_pipeline is None or metadata is None:
        model_pipeline, metadata = load_trained_model()

    thresholds = metadata.get("risk_thresholds", {})
    low_max = float(low_risk_max if low_risk_max is not None else thresholds.get("low_risk_max", DEFAULT_LOW_MAX))
    high_min = float(high_risk_min if high_risk_min is not None else thresholds.get("high_risk_min", DEFAULT_HIGH_MIN))
    if low_max >= high_min:
        raise ValueError("low_risk_max must be strictly smaller than high_risk_min.")

    input_df = pd.DataFrame([cleaned], columns=RAW_FINANCIAL_FEATURES)
    prob = float(model_pipeline.predict_proba(input_df)[0, 1])
    risk_category = classify_risk(prob, low_risk_max=low_max, high_risk_min=high_min)
    explanation = explain_single_prediction(model_pipeline, input_df, top_n=8)

    return {
        "default_probability": round(prob, 4),
        "default_probability_pct": round(prob * 100.0, 2),
        "risk_category": risk_category,
        "model_name": metadata.get("selected_model_name", "Unknown"),
        "model_version": metadata.get("model_version", "1.0.0"),
        "thresholds": {
            "low_risk_max": round(low_max, 2),
            "high_risk_min": round(high_min, 2),
        },
        "cleaned_input": cleaned,
        "explanation": explanation,
        "disclaimer": (
            "Educational prediction only — this is NOT an actual bank lending decision "
            "or a guaranteed outcome."
        ),
    }


def normalize_batch_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize uploaded CSV column names (supports both UCI uppercase and snake_case)."""
    rename_map = {}
    for col in df.columns:
        stripped = str(col).strip()
        if stripped in COLUMN_RENAME_MAP:
            rename_map[col] = COLUMN_RENAME_MAP[stripped]
        else:
            rename_map[col] = stripped.lower()
    return df.rename(columns=rename_map)


def predict_batch_dataframe(
    df: pd.DataFrame,
    model_pipeline: Pipeline | None = None,
    metadata: dict[str, Any] | None = None,
    low_risk_max: float | None = None,
    high_risk_min: float | None = None,
    max_rows: int = 5000,
) -> dict[str, Any]:
    """Validate and predict risk for a batch DataFrame without silently discarding invalid rows."""
    if df is None or len(df) == 0:
        raise ValueError("Uploaded CSV contains no rows.")
    if len(df) > max_rows:
        raise ValueError(f"Uploaded CSV has {len(df):,} rows, exceeding the safety limit of {max_rows:,} rows.")

    norm_df = normalize_batch_columns(df)
    missing_cols = [col for col in RAW_FINANCIAL_FEATURES if col not in norm_df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required feature columns: {', '.join(missing_cols)}")

    if model_pipeline is None or metadata is None:
        model_pipeline, metadata = load_trained_model()

    thresholds = metadata.get("risk_thresholds", {})
    low_max = float(low_risk_max if low_risk_max is not None else thresholds.get("low_risk_max", DEFAULT_LOW_MAX))
    high_min = float(high_risk_min if high_risk_min is not None else thresholds.get("high_risk_min", DEFAULT_HIGH_MIN))

    valid_rows: list[dict[str, float]] = []
    valid_indices: list[int] = []
    invalid_records: list[dict[str, Any]] = []

    for row_idx, row in norm_df.iterrows():
        raw_dict = {col: row[col] for col in RAW_FINANCIAL_FEATURES}
        is_valid, errors, cleaned = validate_borrower_dict(raw_dict)
        if is_valid:
            valid_rows.append(cleaned)
            valid_indices.append(int(row_idx) + 1)  # 1-based row number for humans
        else:
            invalid_records.append(
                {
                    "row_number": int(row_idx) + 1,
                    "reasons": "; ".join(errors),
                }
            )

    if valid_rows:
        X_valid = pd.DataFrame(valid_rows, columns=RAW_FINANCIAL_FEATURES)
        probs = model_pipeline.predict_proba(X_valid)[:, 1]
        categories = [classify_risk(float(p), low_risk_max=low_max, high_risk_min=high_min) for p in probs]

        results_df = X_valid.copy()
        results_df.insert(0, "row_number", valid_indices)
        results_df["default_probability"] = np.round(probs, 4)
        results_df["default_probability_pct"] = np.round(probs * 100.0, 2)
        results_df["risk_category"] = categories
    else:
        results_df = pd.DataFrame(
            columns=["row_number"] + RAW_FINANCIAL_FEATURES + ["default_probability", "default_probability_pct", "risk_category"]
        )

    risk_counts = {
        "Low Risk": int((results_df["risk_category"] == "Low Risk").sum()) if len(results_df) else 0,
        "Medium Risk": int((results_df["risk_category"] == "Medium Risk").sum()) if len(results_df) else 0,
        "High Risk": int((results_df["risk_category"] == "High Risk").sum()) if len(results_df) else 0,
    }

    return {
        "total_rows": int(len(norm_df)),
        "processed_count": int(len(results_df)),
        "invalid_count": int(len(invalid_records)),
        "risk_counts": risk_counts,
        "results_df": results_df,
        "invalid_records": invalid_records,
        "model_name": metadata.get("selected_model_name", "Unknown"),
        "model_version": metadata.get("model_version", "1.0.0"),
        "thresholds": {"low_risk_max": round(low_max, 2), "high_risk_min": round(high_min, 2)},
    }
