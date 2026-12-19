"""Tests for prediction validation, batch scoring, SQLite DB, and app syntax/imports."""

from __future__ import annotations

import py_compile
from pathlib import Path

import pandas as pd
import pytest

from database.db import count_predictions, delete_prediction, fetch_predictions, init_db, insert_prediction
from ml.config import PROJECT_ROOT, RAW_FINANCIAL_FEATURES
from ml.data_loader import load_clean_dataset
from ml.predict import classify_risk, predict_batch_dataframe, predict_single_borrower


def _sample_record() -> dict:
    df = load_clean_dataset()
    return {col: float(df.iloc[0][col]) for col in RAW_FINANCIAL_FEATURES}


def test_classify_risk_boundaries():
    assert classify_risk(0.10, low_risk_max=0.35, high_risk_min=0.60) == "Low Risk"
    assert classify_risk(0.35, low_risk_max=0.35, high_risk_min=0.60) == "Medium Risk"
    assert classify_risk(0.59, low_risk_max=0.35, high_risk_min=0.60) == "Medium Risk"
    assert classify_risk(0.60, low_risk_max=0.35, high_risk_min=0.60) == "High Risk"


def test_single_prediction_and_invalid_input_handling():
    record = _sample_record()
    res = predict_single_borrower(record)
    assert 0.0 <= res["default_probability"] <= 1.0
    assert res["risk_category"] in {"Low Risk", "Medium Risk", "High Risk"}
    assert len(res["explanation"]["top_factors"]) > 0

    # Missing feature must raise ValueError
    bad_missing = dict(record)
    bad_missing.pop("limit_bal")
    with pytest.raises(ValueError, match="Missing required feature"):
        predict_single_borrower(bad_missing)

    # Out-of-range credit limit must raise ValueError
    bad_range = dict(record)
    bad_range["limit_bal"] = -1000
    with pytest.raises(ValueError, match="outside allowed range"):
        predict_single_borrower(bad_range)


def test_batch_prediction_flags_invalid_rows_without_dropping_silently():
    df = load_clean_dataset()[RAW_FINANCIAL_FEATURES].head(5).copy()
    # Introduce 1 invalid row (non-numeric) and 1 out-of-range row
    df = df.astype(object)
    df.loc[1, "limit_bal"] = "INVALID_TEXT"
    df.loc[3, "pay_amt1"] = -500.0

    batch = predict_batch_dataframe(df)
    assert batch["total_rows"] == 5
    assert batch["processed_count"] == 3
    assert batch["invalid_count"] == 2
    assert len(batch["invalid_records"]) == 2
    assert {r["row_number"] for r in batch["invalid_records"]} == {2, 4}
    assert sum(batch["risk_counts"].values()) == 3


def test_batch_prediction_missing_required_column_raises():
    df = pd.DataFrame([{"limit_bal": 50000}])
    with pytest.raises(ValueError, match="missing required feature columns"):
        predict_batch_dataframe(df)


def test_sqlite_crud_operations(tmp_path: Path):
    db_file = tmp_path / "test_creditguard.db"
    init_db(db_file)

    id1 = insert_prediction(
        predicted_probability=0.18,
        risk_category="Low Risk",
        model_name="Random Forest",
        model_version="1.0.0",
        low_risk_max=0.40,
        high_risk_min=0.55,
        source="individual",
        limit_bal=250000,
        pay_0=-1,
        bill_amt1=15000,
        pay_amt1=15000,
        top_factors_summary="Repayment Status — Sep",
        db_path=db_file,
    )
    id2 = insert_prediction(
        predicted_probability=0.78,
        risk_category="High Risk",
        model_name="Random Forest",
        model_version="1.0.0",
        low_risk_max=0.40,
        high_risk_min=0.55,
        source="batch",
        limit_bal=50000,
        pay_0=2,
        bill_amt1=49000,
        pay_amt1=0,
        top_factors_summary="Batch CSV assessment",
        db_path=db_file,
    )

    counts = count_predictions(db_path=db_file)
    assert counts["total"] == 2
    assert counts["Low Risk"] == 1
    assert counts["High Risk"] == 1

    high_only = fetch_predictions(risk_filter="High Risk", db_path=db_file)
    assert len(high_only) == 1
    assert high_only.iloc[0]["assessment_id"] == id2

    sorted_df = fetch_predictions(sort_by="predicted_probability", ascending=True, db_path=db_file)
    assert sorted_df.iloc[0]["assessment_id"] == id1

    assert delete_prediction(id1, db_path=db_file) is True
    assert count_predictions(db_path=db_file)["total"] == 1


def test_streamlit_entrypoint_and_all_pages_compile():
    files = [
        PROJECT_ROOT / "app.py",
        PROJECT_ROOT / "ui_utils.py",
        PROJECT_ROOT / "pages" / "overview.py",
        PROJECT_ROOT / "pages" / "risk_assessment.py",
        PROJECT_ROOT / "pages" / "model_performance.py",
        PROJECT_ROOT / "pages" / "explainable_ai.py",
        PROJECT_ROOT / "pages" / "batch_prediction.py",
        PROJECT_ROOT / "pages" / "prediction_history.py",
        PROJECT_ROOT / "pages" / "about.py",
    ]
    for path in files:
        assert path.exists(), f"Missing page file: {path}"
        py_compile.compile(str(path), doraise=True)
