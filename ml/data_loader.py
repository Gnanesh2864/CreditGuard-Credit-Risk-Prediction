"""Dataset acquisition, loading, validation, and cleaning for CreditGuard."""

from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from ml.config import (
    CLEAN_CSV_PATH,
    COLUMN_RENAME_MAP,
    DEMOGRAPHIC_AUDIT_COLUMNS,
    ID_COLUMN,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RAW_FINANCIAL_FEATURES,
    RAW_XLS_FILENAME,
    RAW_ZIP_FILENAME,
    REPORTS_DIR,
    TARGET_COLUMN,
    UCI_DATASET_URL,
)


def download_uci_dataset(force: bool = False) -> Path:
    """Download and extract the UCI Default of Credit Card Clients dataset.

    Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
    License: CC BY 4.0
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    xls_path = RAW_DATA_DIR / RAW_XLS_FILENAME
    zip_path = RAW_DATA_DIR / RAW_ZIP_FILENAME

    if xls_path.exists() and not force:
        return xls_path

    urllib.request.urlretrieve(UCI_DATASET_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DATA_DIR)

    if xls_path.exists():
        return xls_path

    candidates = list(RAW_DATA_DIR.glob("*.xls*"))
    if not candidates:
        raise FileNotFoundError(f"No Excel file found in {RAW_DATA_DIR} after extracting zip.")
    return candidates[0]


def load_raw_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load the raw UCI Excel file and standardize column names to snake_case."""
    source_path = path or (RAW_DATA_DIR / RAW_XLS_FILENAME)
    if not source_path.exists():
        source_path = download_uci_dataset()

    # The UCI Excel file has an informational row on index 0; column headers are on row 1.
    df = pd.read_excel(source_path, header=1)
    rename_cols = {
        col: COLUMN_RENAME_MAP.get(str(col).strip(), str(col).strip().lower())
        for col in df.columns
    }
    return df.rename(columns=rename_cols)


def clean_and_validate_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate schema, types, missing values, duplicates, and domain codes.

    Note on duplicates:
    - Exact duplicate IDs (if any) are removed.
    - Rows sharing identical feature values + target but having *different* IDs are
      counted and documented rather than blindly removed, because two distinct
      cardholders can legitimately have identical zero-balance inactive accounts.
    """
    required_cols = set(RAW_FINANCIAL_FEATURES + DEMOGRAPHIC_AUDIT_COLUMNS + [TARGET_COLUMN])
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    raw_rows = int(df.shape[0])
    raw_cols = int(df.shape[1])

    missing_before = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().sum() > 0}
    total_missing_before = int(df.isna().sum().sum())

    cleaned = df.copy()

    # Convert all modeling, demographic, and target columns to numeric
    for col in RAW_FINANCIAL_FEATURES + DEMOGRAPHIC_AUDIT_COLUMNS + [TARGET_COLUMN]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Duplicate checks
    duplicate_ids = int(cleaned[ID_COLUMN].duplicated().sum()) if ID_COLUMN in cleaned.columns else 0
    if duplicate_ids > 0:
        cleaned = cleaned.drop_duplicates(subset=[ID_COLUMN], keep="first")

    non_id_cols = [c for c in cleaned.columns if c != ID_COLUMN]
    duplicate_feature_target_rows = int(cleaned.duplicated(subset=non_id_cols).sum())

    # Documented UCI anomalous codes in demographic audit columns:
    # EDUCATION: 1=grad school, 2=university, 3=high school, 4=others. {0,5,6} undocumented -> map to 4.
    edu_anomaly_count = int(cleaned["education"].isin([0, 5, 6]).sum())
    cleaned["education_raw"] = cleaned["education"].astype(int)
    cleaned["education"] = cleaned["education"].replace({0: 4, 5: 4, 6: 4}).astype(int)

    # MARRIAGE: 1=married, 2=single, 3=others. {0} undocumented -> map to 3.
    mar_anomaly_count = int((cleaned["marriage"] == 0).sum())
    cleaned["marriage_raw"] = cleaned["marriage"].astype(int)
    cleaned["marriage"] = cleaned["marriage"].replace({0: 3}).astype(int)

    # Validate binary target
    invalid_target_count = int((~cleaned[TARGET_COLUMN].isin([0, 1])).sum())
    if invalid_target_count > 0:
        cleaned = cleaned[cleaned[TARGET_COLUMN].isin([0, 1])]
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    # Remove non-positive credit limits (invalid domain value)
    non_positive_limit_count = int((cleaned["limit_bal"] <= 0).sum())
    if non_positive_limit_count > 0:
        cleaned = cleaned[cleaned["limit_bal"] > 0]

    # Suspicious value check: negative bill amounts represent credits/overpayments in banking data
    negative_bill_count = int((cleaned[[f"bill_amt{i}" for i in range(1, 7)]] < 0).any(axis=1).sum())

    # Median imputation safety net for any numeric NaNs
    for col in RAW_FINANCIAL_FEATURES:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    cleaned = cleaned.reset_index(drop=True)

    # IQR outlier diagnostics on key numerical columns (kept, NOT deleted — high-limit clients are real)
    outliers_iqr: dict[str, dict[str, float | int]] = {}
    for col in ["limit_bal", "bill_amt1", "pay_amt1", "age"]:
        s = cleaned[col].dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        cnt = int(((s < lower) | (s > upper)).sum())
        outliers_iqr[col] = {
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "lower_fence": round(lower, 2),
            "upper_fence": round(upper, 2),
            "outlier_count": cnt,
            "outlier_pct": round(100.0 * cnt / len(s), 2),
        }

    counts = cleaned[TARGET_COLUMN].value_counts().sort_index().to_dict()
    default_rate = float(cleaned[TARGET_COLUMN].mean())
    n_neg = int(counts.get(0, 0))
    n_pos = int(counts.get(1, 0))

    quality_report: dict[str, Any] = {
        "dataset_name": "UCI Default of Credit Card Clients",
        "dataset_id": 350,
        "source_url": "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients",
        "license": "CC BY 4.0",
        "citation": (
            "Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques "
            "for the predictive accuracy of probability of default of credit card clients. "
            "Expert Systems with Applications, 36(2), 2473-2480."
        ),
        "primary_dataset_fallback_reason": (
            "Primary dataset 'Give Me Some Credit' (Kaggle) requires Kaggle API credentials, "
            "which were not configured in this environment. Per instructions, the documented "
            "public fallback dataset (UCI Default of Credit Card Clients) was downloaded and used."
        ),
        "raw_rows": raw_rows,
        "raw_columns": raw_cols,
        "cleaned_rows": int(cleaned.shape[0]),
        "cleaned_columns": int(cleaned.shape[1]),
        "missing_values_before": missing_before,
        "total_missing_before": total_missing_before,
        "total_missing_after": int(cleaned.isna().sum().sum()),
        "duplicate_ids_removed": duplicate_ids,
        "duplicate_feature_target_rows_documented": duplicate_feature_target_rows,
        "education_undocumented_codes_mapped": edu_anomaly_count,
        "marriage_undocumented_codes_mapped": mar_anomaly_count,
        "invalid_target_rows_removed": invalid_target_count,
        "non_positive_limit_rows_removed": non_positive_limit_count,
        "rows_with_negative_bill_amounts": negative_bill_count,
        "target_distribution": {
            "non_default_0": n_neg,
            "default_1": n_pos,
            "default_rate": round(default_rate, 6),
            "default_rate_pct": round(default_rate * 100.0, 2),
            "non_default_pct": round((1.0 - default_rate) * 100.0, 2),
            "imbalance_ratio": round(n_neg / max(n_pos, 1), 3),
        },
        "outliers_iqr": outliers_iqr,
        "raw_financial_features_used": RAW_FINANCIAL_FEATURES,
        "demographic_columns_excluded_from_model": DEMOGRAPHIC_AUDIT_COLUMNS,
    }
    return cleaned, quality_report


def prepare_dataset(force_download: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run download (if needed) -> load -> validate/clean -> save processed CSV & report."""
    if force_download:
        download_uci_dataset(force=True)
    raw_df = load_raw_dataset()
    cleaned_df, report = clean_and_validate_dataset(raw_df)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(CLEAN_CSV_PATH, index=False)

    with open(REPORTS_DIR / "data_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return cleaned_df, report


def load_clean_dataset() -> pd.DataFrame:
    """Load the cleaned CSV dataset, preparing it automatically if absent."""
    if not CLEAN_CSV_PATH.exists():
        df, _ = prepare_dataset()
        return df
    return pd.read_csv(CLEAN_CSV_PATH)


def load_data_quality_report() -> dict[str, Any]:
    """Load the persisted data quality report JSON."""
    path = REPORTS_DIR / "data_quality_report.json"
    if not path.exists():
        _, report = prepare_dataset()
        return report
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    df, report = prepare_dataset()
    print(f"Dataset: {report['dataset_name']}")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Missing values before/after: {report['total_missing_before']} / {report['total_missing_after']}")
    print(f"Default rate: {report['target_distribution']['default_rate_pct']}%")
    print(f"Imbalance ratio (non-default : default): {report['target_distribution']['imbalance_ratio']} : 1")
