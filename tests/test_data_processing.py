"""Tests for dataset loading, cleaning, feature engineering, and splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.config import (
    ALL_MODEL_FEATURES,
    DEMOGRAPHIC_AUDIT_COLUMNS,
    RAW_FINANCIAL_FEATURES,
    TARGET_COLUMN,
)
from ml.data_loader import clean_and_validate_dataset, load_clean_dataset
from ml.feature_engineering import engineer_features
from ml.preprocessing import build_logistic_preprocessor, build_tree_preprocessor, split_dataset


def test_clean_dataset_loads_with_expected_schema():
    df = load_clean_dataset()
    assert len(df) == 30000
    for col in RAW_FINANCIAL_FEATURES + DEMOGRAPHIC_AUDIT_COLUMNS + [TARGET_COLUMN]:
        assert col in df.columns
    assert int(df[RAW_FINANCIAL_FEATURES + [TARGET_COLUMN]].isna().sum().sum()) == 0
    assert set(df[TARGET_COLUMN].unique()).issubset({0, 1})


def test_clean_and_validate_maps_undocumented_codes_and_removes_bad_limits():
    sample = load_clean_dataset().head(10).copy()
    sample.loc[0, "education"] = 0
    sample.loc[1, "education"] = 6
    sample.loc[2, "marriage"] = 0
    sample.loc[3, "limit_bal"] = -500
    cleaned, report = clean_and_validate_dataset(sample)
    assert len(cleaned) == 9
    assert report["non_positive_limit_rows_removed"] == 1
    assert set(cleaned["education"].unique()).issubset({1, 2, 3, 4})
    assert set(cleaned["marriage"].unique()).issubset({1, 2, 3})


def test_feature_engineering_handles_zero_and_negative_bills_safely():
    row = {col: 0.0 for col in RAW_FINANCIAL_FEATURES}
    row["limit_bal"] = 100000.0
    row["bill_amt1"] = 0.0
    row["bill_amt2"] = -250.0
    row["pay_amt1"] = 500.0
    row["pay_0"] = 2.0
    row["pay_2"] = 1.0
    df = pd.DataFrame([row])

    eng = engineer_features(df)
    assert list(eng.columns) == ALL_MODEL_FEATURES
    assert np.isfinite(eng.to_numpy(dtype=float)).all()
    assert eng.loc[0, "payment_ratio_latest"] == 1.0  # paid on zero bill
    assert eng.loc[0, "num_delayed_months"] == 2.0
    assert eng.loc[0, "severe_delay_count"] == 1.0
    assert eng.loc[0, "max_delinquency"] == 2.0


def test_feature_engineering_missing_column_raises():
    with pytest.raises(ValueError, match="missing columns"):
        engineer_features(pd.DataFrame([{"limit_bal": 10000}]))


def test_stratified_split_excludes_demographics_and_preserves_target_rate():
    df = load_clean_dataset()
    split = split_dataset(df)

    # Exact 64 / 16 / 20 partition
    assert len(split.X_train) == 19200
    assert len(split.X_val) == 4800
    assert len(split.X_test) == 6000

    # Zero sensitive demographic columns inside model matrices
    for col in DEMOGRAPHIC_AUDIT_COLUMNS:
        assert col not in split.X_train.columns
        assert col not in split.X_val.columns
        assert col not in split.X_test.columns
        assert col in split.audit_test.columns

    # Stratification keeps default prevalence nearly identical
    assert abs(split.y_train.mean() - split.y_val.mean()) < 0.002
    assert abs(split.y_train.mean() - split.y_test.mean()) < 0.002


def test_preprocessing_pipelines_produce_clean_matrices():
    df = load_clean_dataset().head(200)
    X = df[RAW_FINANCIAL_FEATURES].copy()
    # Inject a NaN to test median imputation inside pipelines
    X.loc[X.index[0], "bill_amt1"] = np.nan

    lr_prep = build_logistic_preprocessor()
    X_lr = lr_prep.fit_transform(X)
    assert X_lr.shape == (200, len(ALL_MODEL_FEATURES))
    assert np.isfinite(X_lr).all()
    # Standardized columns should have near-zero mean
    assert abs(X_lr.mean()) < 1e-6

    tree_prep = build_tree_preprocessor()
    X_tree = tree_prep.fit_transform(X)
    assert X_tree.shape == (200, len(ALL_MODEL_FEATURES))
    assert np.isfinite(X_tree).all()
