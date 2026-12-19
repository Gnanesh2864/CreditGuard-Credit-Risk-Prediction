"""Page 5 — Batch CSV Prediction with Strict Validation & Downloadable Results."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from database.db import insert_prediction
from ml.config import RAW_FINANCIAL_FEATURES, RISK_COLORS
from ml.predict import predict_batch_dataframe
from ui_utils import (
    apply_plotly_theme,
    get_cached_dataset,
    get_cached_model,
    render_educational_banner,
    render_kpi_card,
    render_page_header,
)

MAX_UPLOAD_MB = 10

render_page_header(
    "Batch Credit Risk Prediction",
    "Upload a CSV containing multiple borrower profiles, validate every row, view risk segmentation, and download scored results.",
)
render_educational_banner()

try:
    model_pipeline, metadata = get_cached_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

thresholds = metadata.get("risk_thresholds", {"low_risk_max": 0.40, "high_risk_min": 0.55})

with st.expander("Required CSV Schema & Sample Template", expanded=False):
    st.write(
        "Your CSV must include these **19 raw financial columns** (both `snake_case` and original UCI uppercase names are accepted). "
        "Demographic columns are ignored even if present."
    )
    st.code(", ".join(RAW_FINANCIAL_FEATURES), language="text")

    # Provide a ready-to-download real 20-row sample CSV (with 1 deliberately invalid row option? Keep clean valid sample)
    sample_df = get_cached_dataset()[RAW_FINANCIAL_FEATURES].head(20)
    st.download_button(
        label="Download 20-Row Sample CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="creditguard_sample_batch.csv",
        mime="text/csv",
    )

uploaded = st.file_uploader(
    f"Upload Borrower CSV (max {MAX_UPLOAD_MB} MB, up to 5,000 rows)",
    type=["csv"],
)

save_batch_to_db = st.checkbox(
    "Log scored batch records into SQLite Prediction History (up to first 100 rows)",
    value=False,
    help="Disabled by default to keep your prediction history uncluttered during large test uploads.",
)

if uploaded is not None:
    if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File exceeds the {MAX_UPLOAD_MB} MB safety limit.")
        st.stop()

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        st.stop()

    try:
        with st.spinner("Validating records and generating predictions..."):
            batch_result = predict_batch_dataframe(
                df=raw_df,
                model_pipeline=model_pipeline,
                metadata=metadata,
                low_risk_max=thresholds["low_risk_max"],
                high_risk_min=thresholds["high_risk_min"],
            )
    except ValueError as exc:
        st.error(f"CSV validation error: {exc}")
        st.stop()

    results_df = batch_result["results_df"]
    invalid_records = batch_result["invalid_records"]
    rc = batch_result["risk_counts"]

    # Optional DB logging
    if save_batch_to_db and len(results_df) > 0:
        to_log = results_df.head(100)
        for _, row in to_log.iterrows():
            insert_prediction(
                predicted_probability=float(row["default_probability"]),
                risk_category=str(row["risk_category"]),
                model_name=batch_result["model_name"],
                model_version=batch_result["model_version"],
                low_risk_max=batch_result["thresholds"]["low_risk_max"],
                high_risk_min=batch_result["thresholds"]["high_risk_min"],
                source="batch",
                limit_bal=float(row["limit_bal"]),
                pay_0=float(row["pay_0"]),
                bill_amt1=float(row["bill_amt1"]),
                pay_amt1=float(row["pay_amt1"]),
                top_factors_summary="Batch CSV assessment",
            )
        st.success(f"Logged {len(to_log)} batch prediction records into SQLite Prediction History.")

    st.markdown("### Batch Processing Summary")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Processed Records", f"{batch_result['processed_count']:,}", f"of {batch_result['total_rows']:,} uploaded")
    with k2:
        render_kpi_card("Invalid Records", f"{batch_result['invalid_count']:,}", "Flagged, not silently dropped", accent="#64748b")
    with k3:
        render_kpi_card("Low Risk", f"{rc['Low Risk']:,}", f"p < {thresholds['low_risk_max']:.2f}", accent=RISK_COLORS["Low Risk"])
    with k4:
        render_kpi_card("Medium Risk", f"{rc['Medium Risk']:,}", f"{thresholds['low_risk_max']:.2f} ≤ p < {thresholds['high_risk_min']:.2f}", accent=RISK_COLORS["Medium Risk"])
    with k5:
        render_kpi_card("High Risk", f"{rc['High Risk']:,}", f"p ≥ {thresholds['high_risk_min']:.2f}", accent=RISK_COLORS["High Risk"])

    if len(results_df) > 0:
        c_chart, c_dl = st.columns([1.4, 1])
        with c_chart:
            bands = ["Low Risk", "Medium Risk", "High Risk"]
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=bands,
                        y=[rc[b] for b in bands],
                        marker_color=[RISK_COLORS[b] for b in bands],
                        text=[f"{rc[b]:,}" for b in bands],
                        textposition="outside",
                    )
                ]
            )
            fig.update_layout(
                title="Batch Risk Distribution (Model Predictions)",
                yaxis_title="Number of Borrowers",
                yaxis_range=[0, max(rc.values()) * 1.22 if max(rc.values()) else 5],
            )
            st.plotly_chart(apply_plotly_theme(fig, height=320), use_container_width=True)

        with c_dl:
            st.markdown("#### Download Results")
            st.write(
                f"Scored with **{batch_result['model_name']}** (v{batch_result['model_version']}). "
                "Output includes original features, predicted probability, and risk category."
            )
            st.download_button(
                label="Download Scored Predictions CSV",
                data=results_df.to_csv(index=False).encode("utf-8"),
                file_name="creditguard_batch_predictions.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )

        st.markdown("#### Scored Records Preview")
        st.dataframe(results_df.head(200), use_container_width=True, hide_index=True)

    if invalid_records:
        st.warning(
            f"**{len(invalid_records)} invalid record(s) were detected and NOT silently discarded.** "
            "Review the validation issues below:"
        )
        inv_df = pd.DataFrame(invalid_records)
        st.dataframe(inv_df, use_container_width=True, hide_index=True)
        st.download_button(
            label="Download Invalid Records Report CSV",
            data=inv_df.to_csv(index=False).encode("utf-8"),
            file_name="creditguard_invalid_rows.csv",
            mime="text/csv",
        )
else:
    st.info("Upload a CSV file above to begin batch scoring, or download the 20-row sample template first.")
