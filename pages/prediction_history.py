"""Page 6 — SQLite Prediction History with Filtering & Sorting."""

from __future__ import annotations

import streamlit as st

from database.db import count_predictions, delete_prediction, fetch_predictions
from ml.config import RISK_COLORS
from ui_utils import render_educational_banner, render_kpi_card, render_page_header

render_page_header(
    "Prediction History",
    "Browse, filter, and sort previous credit risk assessments persisted locally in SQLite (no personal identifiers stored).",
)
render_educational_banner()

counts = count_predictions()
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Total Saved", f"{counts['total']:,}", "SQLite database records")
with k2:
    render_kpi_card("Low Risk", f"{counts['Low Risk']:,}", "Saved assessments", accent=RISK_COLORS["Low Risk"])
with k3:
    render_kpi_card("Medium Risk", f"{counts['Medium Risk']:,}", "Saved assessments", accent=RISK_COLORS["Medium Risk"])
with k4:
    render_kpi_card("High Risk", f"{counts['High Risk']:,}", "Saved assessments", accent=RISK_COLORS["High Risk"])

st.markdown("---")
fc1, fc2, fc3, fc4 = st.columns(4)
risk_filter = fc1.selectbox("Filter by Risk Category", ["All", "Low Risk", "Medium Risk", "High Risk"])
source_filter = fc2.selectbox("Filter by Source", ["All", "individual", "batch"])
sort_by = fc3.selectbox(
    "Sort By",
    options=["timestamp_utc", "predicted_probability", "risk_category", "limit_bal"],
    format_func=lambda k: {
        "timestamp_utc": "Timestamp",
        "predicted_probability": "Predicted Probability",
        "risk_category": "Risk Category",
        "limit_bal": "Credit Limit",
    }[k],
)
sort_order = fc4.selectbox("Order", ["Newest / Highest First", "Oldest / Lowest First"])

df_hist = fetch_predictions(
    risk_filter=risk_filter,
    source_filter=source_filter,
    sort_by=sort_by,
    ascending=(sort_order == "Oldest / Lowest First"),
    limit=500,
)

if df_hist.empty:
    st.info(
        "No matching prediction records found yet. Run an assessment on the **Credit Risk Assessment** "
        "page (or enable logging on **Batch Prediction**) to populate your local SQLite history."
    )
else:
    display_df = df_hist.copy()
    display_df["predicted_probability_pct"] = (display_df["predicted_probability"] * 100).round(2)
    cols_show = [
        "assessment_id",
        "timestamp_utc",
        "predicted_probability_pct",
        "risk_category",
        "source",
        "model_name",
        "model_version",
        "limit_bal",
        "pay_0",
        "top_factors_summary",
    ]
    st.dataframe(
        display_df[cols_show].rename(
            columns={
                "assessment_id": "Assessment ID",
                "timestamp_utc": "Timestamp (UTC)",
                "predicted_probability_pct": "Default Prob (%)",
                "risk_category": "Risk Category",
                "source": "Source",
                "model_name": "Model",
                "model_version": "Version",
                "limit_bal": "Credit Limit (NT$)",
                "pay_0": "Latest Pay Status",
                "top_factors_summary": "Top Factors",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    col_dl, col_del = st.columns([1.2, 1.5])
    with col_dl:
        st.download_button(
            label="Export Filtered History CSV",
            data=df_hist.to_csv(index=False).encode("utf-8"),
            file_name="creditguard_prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_del:
        with st.expander("Delete a Single Assessment Record"):
            del_id = st.selectbox("Select Assessment ID to remove", options=df_hist["assessment_id"].tolist())
            if st.button("Delete Selected Record", type="secondary"):
                if delete_prediction(del_id):
                    st.success(f"Deleted record {del_id}.")
                    st.rerun()
