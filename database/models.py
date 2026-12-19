"""Simple dataclass record model for CreditGuard SQLite prediction history."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PredictionRecord:
    """Represents a single saved borrower risk assessment (no PII stored)."""

    assessment_id: str
    timestamp_utc: str
    predicted_probability: float
    risk_category: str
    model_name: str
    model_version: str
    low_risk_max: float
    high_risk_min: float
    source: str  # 'individual' or 'batch'
    limit_bal: float
    pay_0: float
    bill_amt1: float
    pay_amt1: float
    top_factors_summary: str
