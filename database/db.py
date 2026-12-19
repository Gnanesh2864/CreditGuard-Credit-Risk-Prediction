"""SQLite persistence layer using parameterized queries (zero raw string SQL).

Avoids storing sensitive personal information (names, emails, addresses, IDs).
Stores only numeric assessment metadata, probability, risk band, and timestamp.
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ml.config import DB_PATH


def get_db_path(db_path: Path | str | None = None) -> Path:
    """Resolve the SQLite database file path (supports env override for tests/custom setups)."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("CREDITGUARD_DB_PATH")
    if env_path:
        return Path(env_path)
    return DB_PATH


def init_db(db_path: Path | str | None = None) -> Path:
    """Create the SQLite database file and schema if they do not exist."""
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                assessment_id TEXT PRIMARY KEY,
                timestamp_utc TEXT NOT NULL,
                predicted_probability REAL NOT NULL,
                risk_category TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                low_risk_max REAL NOT NULL,
                high_risk_min REAL NOT NULL,
                source TEXT NOT NULL DEFAULT 'individual',
                limit_bal REAL,
                pay_0 REAL,
                bill_amt1 REAL,
                pay_amt1 REAL,
                top_factors_summary TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_prediction_timestamp
            ON prediction_history (timestamp_utc DESC)
            """
        )
        conn.commit()
    return path


def insert_prediction(
    predicted_probability: float,
    risk_category: str,
    model_name: str,
    model_version: str,
    low_risk_max: float,
    high_risk_min: float,
    source: str = "individual",
    limit_bal: float | None = None,
    pay_0: float | None = None,
    bill_amt1: float | None = None,
    pay_amt1: float | None = None,
    top_factors_summary: str = "",
    db_path: Path | str | None = None,
) -> str:
    """Insert one prediction assessment record and return its generated assessment_id."""
    path = init_db(db_path)
    assessment_id = f"CG-{uuid.uuid4().hex[:8].upper()}"
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO prediction_history (
                assessment_id, timestamp_utc, predicted_probability, risk_category,
                model_name, model_version, low_risk_max, high_risk_min, source,
                limit_bal, pay_0, bill_amt1, pay_amt1, top_factors_summary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                assessment_id,
                timestamp_utc,
                float(predicted_probability),
                str(risk_category),
                str(model_name),
                str(model_version),
                float(low_risk_max),
                float(high_risk_min),
                str(source),
                float(limit_bal) if limit_bal is not None else None,
                float(pay_0) if pay_0 is not None else None,
                float(bill_amt1) if bill_amt1 is not None else None,
                float(pay_amt1) if pay_amt1 is not None else None,
                str(top_factors_summary)[:500],
            ),
        )
        conn.commit()
    return assessment_id


def fetch_predictions(
    risk_filter: str | None = None,
    source_filter: str | None = None,
    sort_by: str = "timestamp_utc",
    ascending: bool = False,
    limit: int = 500,
    db_path: Path | str | None = None,
) -> pd.DataFrame:
    """Retrieve prediction history with safe allow-listed filtering and sorting."""
    path = init_db(db_path)
    allowed_sort_cols = {
        "timestamp_utc": "timestamp_utc",
        "predicted_probability": "predicted_probability",
        "risk_category": "risk_category",
        "assessment_id": "assessment_id",
        "limit_bal": "limit_bal",
    }
    order_col = allowed_sort_cols.get(sort_by, "timestamp_utc")
    direction = "ASC" if ascending else "DESC"

    clauses: list[str] = []
    params: list[Any] = []
    if risk_filter and risk_filter != "All":
        clauses.append("risk_category = ?")
        params.append(risk_filter)
    if source_filter and source_filter != "All":
        clauses.append("source = ?")
        params.append(source_filter)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = (
        f"SELECT assessment_id, timestamp_utc, predicted_probability, risk_category, "
        f"model_name, model_version, low_risk_max, high_risk_min, source, "
        f"limit_bal, pay_0, bill_amt1, pay_amt1, top_factors_summary "
        f"FROM prediction_history {where_sql} "
        f"ORDER BY {order_col} {direction} LIMIT ?"
    )
    params.append(int(max(1, min(limit, 5000))))

    with sqlite3.connect(path) as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def count_predictions(db_path: Path | str | None = None) -> dict[str, int]:
    """Return total and per-risk-category counts stored in SQLite."""
    path = init_db(db_path)
    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            "SELECT risk_category, COUNT(*) FROM prediction_history GROUP BY risk_category"
        ).fetchall()
    counts = {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0}
    for cat, n in rows:
        if cat in counts:
            counts[cat] = int(n)
    counts["total"] = sum(counts.values())
    return counts


def delete_prediction(assessment_id: str, db_path: Path | str | None = None) -> bool:
    """Delete one record by assessment_id using a parameterized query."""
    path = init_db(db_path)
    with sqlite3.connect(path) as conn:
        cur = conn.execute(
            "DELETE FROM prediction_history WHERE assessment_id = ?",
            (str(assessment_id),),
        )
        conn.commit()
        return cur.rowcount > 0
