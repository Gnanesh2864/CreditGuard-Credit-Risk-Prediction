"""Financial feature engineering for CreditGuard.

Every derived feature is calculated strictly from a single borrower's row.
Zero cross-row statistics are used, which prevents data leakage between
training, validation, test, and real-time inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ml.config import (
    ALL_MODEL_FEATURES,
    BILL_COLS,
    PAY_AMT_COLS,
    PAY_STATUS_COLS,
    RAW_FINANCIAL_FEATURES,
)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create 12 financially meaningful credit-risk features from raw UCI features.

    Safe division rules:
    - Utilization: divides bill statement by max(limit_bal, 1.0), clipped to [-0.5, 5.0].
    - Payment ratio: when bill_amt > 1.0, computes pay_amt / bill_amt clipped to [0.0, 5.0].
      When bill_amt <= 1.0 (zero/credit balance), ratio is 1.0 if a payment was made else 0.0.
    """
    missing = [col for col in RAW_FINANCIAL_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Cannot engineer features; missing columns: {missing}")

    out = df[RAW_FINANCIAL_FEATURES].copy()
    for col in RAW_FINANCIAL_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Fill any isolated missing values safely before ratio math; imputer in pipeline handles the rest
    limit = np.maximum(out["limit_bal"].to_numpy(dtype=float), 1.0)
    bills = out[BILL_COLS].to_numpy(dtype=float)
    payments = out[PAY_AMT_COLS].to_numpy(dtype=float)
    pay_status = out[PAY_STATUS_COLS].to_numpy(dtype=float)

    # 1. Credit utilization ratios (latest, 6m average, 6m peak)
    util = np.clip(bills / limit[:, None], -0.5, 5.0)
    out["utilization_latest"] = util[:, 0]
    out["utilization_mean"] = np.nanmean(util, axis=1)
    out["utilization_max"] = np.nanmax(util, axis=1)

    # 2. Payment-to-bill ratios (latest, 6m average)
    valid_bill = np.where(bills > 1.0, bills, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        pay_ratio = np.clip(payments / valid_bill, 0.0, 5.0)
    pay_ratio = np.where(
        np.isnan(pay_ratio),
        np.where(payments > 0, 1.0, 0.0),
        pay_ratio,
    )
    out["payment_ratio_latest"] = pay_ratio[:, 0]
    out["payment_ratio_mean"] = np.nanmean(pay_ratio, axis=1)

    # 3. 6-month cumulative exposure & repayment totals
    out["total_bill_6m"] = np.nansum(bills, axis=1)
    out["total_paid_6m"] = np.nansum(payments, axis=1)
    out["bill_trend_6m"] = bills[:, 0] - bills[:, -1]
    out["net_balance_change"] = out["total_bill_6m"] - out["total_paid_6m"]

    # 4. Repayment delinquency severity & persistence
    positive_delay = np.clip(pay_status, 0.0, None)
    out["max_delinquency"] = np.nanmax(positive_delay, axis=1)
    out["num_delayed_months"] = np.nansum(pay_status >= 1, axis=1).astype(float)
    out["severe_delay_count"] = np.nansum(pay_status >= 2, axis=1).astype(float)

    return out[ALL_MODEL_FEATURES]


class FeatureEngineerTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer wrapper so feature engineering lives inside pipelines."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=RAW_FINANCIAL_FEATURES)
        return engineer_features(X)

    def get_feature_names_out(self, input_features=None):
        return np.array(ALL_MODEL_FEATURES)
