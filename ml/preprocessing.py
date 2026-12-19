"""Reproducible stratified data splitting and Scikit-learn preprocessing pipelines."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.config import (
    DEMOGRAPHIC_AUDIT_COLUMNS,
    RANDOM_SEED,
    RAW_FINANCIAL_FEATURES,
    TARGET_COLUMN,
    TEST_SIZE,
    VAL_SIZE,
)
from ml.feature_engineering import FeatureEngineerTransformer


@dataclass
class DatasetSplit:
    """Container holding stratified train / validation / test splits + audit demographics."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    audit_train: pd.DataFrame
    audit_val: pd.DataFrame
    audit_test: pd.DataFrame


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_SEED,
) -> DatasetSplit:
    """Create a leakage-free stratified 64% / 16% / 20% train / val / test split.

    Demographic columns are separated into `audit_*` DataFrames and NEVER passed
    into `X_train`, `X_val`, or `X_test`.
    """
    X = df[RAW_FINANCIAL_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    audit_cols = [c for c in DEMOGRAPHIC_AUDIT_COLUMNS if c in df.columns]
    audit = df[audit_cols].copy()

    # Step 1: Isolate the final untouched test set (20%)
    X_temp, X_test, y_temp, y_test, audit_temp, audit_test = train_test_split(
        X, y, audit, test_size=test_size, stratify=y, random_state=random_state
    )

    # Step 2: Split remaining 80% into train (64% total) and validation (16% total)
    X_train, X_val, y_train, y_val, audit_train, audit_val = train_test_split(
        X_temp, y_temp, audit_temp, test_size=val_size, stratify=y_temp, random_state=random_state
    )

    return DatasetSplit(
        X_train=X_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        audit_train=audit_train.reset_index(drop=True),
        audit_val=audit_val.reset_index(drop=True),
        audit_test=audit_test.reset_index(drop=True),
    )


def build_logistic_preprocessor() -> Pipeline:
    """Preprocessing pipeline for Logistic Regression: engineer -> impute -> standardize."""
    return Pipeline(
        steps=[
            ("feature_engineering", FeatureEngineerTransformer()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def build_tree_preprocessor() -> Pipeline:
    """Preprocessing pipeline for Random Forest: engineer -> impute (no scaling needed)."""
    return Pipeline(
        steps=[
            ("feature_engineering", FeatureEngineerTransformer()),
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
