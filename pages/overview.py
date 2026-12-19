"""Page 1 — Overview Dashboard (clearly distinguishes actual dataset stats vs model predictions)."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database.db import count_predictions
from ml.config import RISK_COLORS, TARGET_COLUMN
from ui_utils import (
    apply_plotly_theme,
    get_cached_dataset,
    get_cached_json,
    get_cached_quality_report,
    render_educational_banner,
    render_kpi_card,
    render_page_header,
)

render_page_header(
    "Overview Dashboard",
    "Portfolio-level view of the UCI Default of Credit Card Clients dataset and real CreditGuard model evaluation outputs.",
)
render_educational_banner()

quality = get_cached_quality_report()
comparison = get_cached_json("model_comparison.json")
importance = get_cached_json("feature_importance.json")
df = get_cached_dataset()
saved_counts = count_predictions()

if not comparison:
    st.error("Model artifacts are missing. Run `python -m ml.train` to train the models first.")
    st.stop()

selected_model = comparison["selected_model_name"]
test_metrics = comparison["test_metrics_tuned"][selected_model]
target_dist = quality["target_distribution"]
band_summary = comparison["test_risk_band_summary"]

# ------------------------------------------------------------------
# Section A: Actual Dataset Statistics
# ------------------------------------------------------------------
st.markdown(
    '<div class="cg-section-title">Dataset Summary &nbsp;<span class="cg-tag-actual">Actual Dataset</span></div>',
    unsafe_allow_html=True,
)
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Total Dataset Records", f"{quality['cleaned_rows']:,}", "UCI Credit Card Clients (2005)")
with c2:
    render_kpi_card(
        "Actual Defaults (y = 1)",
        f"{target_dist['default_1']:,}",
        f"{target_dist['default_rate_pct']:.2f}% of dataset",
        accent="#dc2626",
    )
with c3:
    render_kpi_card(
        "Actual Non-Defaults (y = 0)",
        f"{target_dist['non_default_0']:,}",
        f"{target_dist['non_default_pct']:.2f}% of dataset",
        accent="#2563eb",
    )
with c4:
    render_kpi_card(
        "Class Imbalance Ratio",
        f"{target_dist['imbalance_ratio']:.2f} : 1",
        "Non-default to default borrowers",
        accent="#102a43",
    )

# ------------------------------------------------------------------
# Section B: Model Evaluation & Predicted Risk Indicators
# ------------------------------------------------------------------
st.markdown(
    f'<div class="cg-section-title">Selected Model Performance ({selected_model}) &nbsp;<span class="cg-tag-pred">Model Evaluation (Test Set)</span></div>',
    unsafe_allow_html=True,
)
m1, m2, m3, m4 = st.columns(4)
with m1:
    render_kpi_card("Test ROC-AUC", f"{test_metrics['roc_auc']:.4f}", "Untouched 6,000-row test set", accent="#2563eb")
with m2:
    render_kpi_card("Test PR-AUC", f"{test_metrics['pr_auc']:.4f}", f"Baseline prevalence: {target_dist['default_rate']:.4f}", accent="#2563eb")
with m3:
    render_kpi_card("Default Recall", f"{test_metrics['recall']*100:.1f}%", f"At threshold {test_metrics['threshold']:.2f}", accent="#059669")
with m4:
    render_kpi_card("Saved App Assessments", f"{saved_counts['total']:,}", f"High: {saved_counts['High Risk']} · Med: {saved_counts['Medium Risk']} · Low: {saved_counts['Low Risk']}")

st.markdown("---")

# ------------------------------------------------------------------
# Interactive Charts Row 1: Actual Default Distribution & Risk Bands
# ------------------------------------------------------------------
col_left, col_right = st.columns(2)

with col_left:
    st.markdown('<span class="cg-tag-actual">Actual Dataset</span>', unsafe_allow_html=True)
    fig_target = go.Figure(
        data=[
            go.Bar(
                x=["Non-Default (0)", "Default (1)"],
                y=[target_dist["non_default_0"], target_dist["default_1"]],
                marker_color=["#2563eb", "#dc2626"],
                text=[
                    f"{target_dist['non_default_0']:,} ({target_dist['non_default_pct']:.1f}%)",
                    f"{target_dist['default_1']:,} ({target_dist['default_rate_pct']:.1f}%)",
                ],
                textposition="outside",
            )
        ]
    )
    fig_target.update_layout(
        title="Actual Target Distribution (Default Next Month)",
        yaxis_title="Number of Borrowers",
        yaxis_range=[0, target_dist["non_default_0"] * 1.18],
    )
    st.plotly_chart(apply_plotly_theme(fig_target, height=340), use_container_width=True)

with col_right:
    st.markdown('<span class="cg-tag-pred">Model Predictions (Test Set)</span>', unsafe_allow_html=True)
    bands = ["Low Risk", "Medium Risk", "High Risk"]
    band_counts = [band_summary[b]["count"] for b in bands]
    band_obs = [band_summary[b]["observed_default_rate_pct"] for b in bands]
    fig_bands = go.Figure(
        data=[
            go.Bar(
                x=bands,
                y=band_counts,
                marker_color=[RISK_COLORS[b] for b in bands],
                text=[f"{c:,} ({obs:.1f}% actual default)" for c, obs in zip(band_counts, band_obs)],
                textposition="outside",
            )
        ]
    )
    fig_bands.update_layout(
        title="Test-Set Risk Segmentation (Model-Predicted Bands)",
        yaxis_title="Borrowers in Test Set (n = 6,000)",
        yaxis_range=[0, max(band_counts) * 1.24],
    )
    st.plotly_chart(apply_plotly_theme(fig_bands, height=340), use_container_width=True)

# ------------------------------------------------------------------
# Interactive Charts Row 2: Default Probability Hist & Top Features
# ------------------------------------------------------------------
col_l2, col_r2 = st.columns(2)

with col_l2:
    st.markdown('<span class="cg-tag-pred">Model Predictions (Test Set)</span>', unsafe_allow_html=True)
    prob_dist = comparison["test_probability_distribution"]
    edges = prob_dist["bin_edges"]
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
    fig_hist = go.Figure(
        data=[
            go.Bar(
                x=centers,
                y=prob_dist["counts"],
                marker_color="#2563eb",
                width=(edges[1] - edges[0]) * 0.9,
            )
        ]
    )
    thresholds = comparison["risk_thresholds"]
    fig_hist.add_vline(x=thresholds["low_risk_max"], line_dash="dash", line_color="#059669", annotation_text="Low/Med")
    fig_hist.add_vline(x=thresholds["high_risk_min"], line_dash="dash", line_color="#dc2626", annotation_text="Med/High")
    fig_hist.update_layout(
        title="Distribution of Predicted Default Probabilities",
        xaxis_title="Predicted Probability of Default",
        yaxis_title="Count of Test Borrowers",
    )
    st.plotly_chart(apply_plotly_theme(fig_hist, height=340), use_container_width=True)

with col_r2:
    st.markdown('<span class="cg-tag-pred">Model Feature Importance</span>', unsafe_allow_html=True)
    top_feats = importance.get("selected_model_importance", [])[:10][::-1]
    fig_imp = go.Figure(
        data=[
            go.Bar(
                x=[f["importance"] for f in top_feats],
                y=[f["label"] for f in top_feats],
                orientation="h",
                marker_color="#1d4ed8",
            )
        ]
    )
    fig_imp.update_layout(
        title=f"Top 10 Features — {selected_model}",
        xaxis_title=top_feats[0]["metric"] if top_feats else "Importance",
    )
    st.plotly_chart(apply_plotly_theme(fig_imp, height=340), use_container_width=True)

# ------------------------------------------------------------------
# Interactive Exploration Row 3: Repayment Status & Credit Limit
# ------------------------------------------------------------------
st.markdown(
    '<div class="cg-section-title">Historical Credit Risk Drivers &nbsp;<span class="cg-tag-actual">Actual Dataset</span></div>',
    unsafe_allow_html=True,
)
col_l3, col_r3 = st.columns(2)

with col_l3:
    pay_stats = (
        df.groupby("pay_0")[TARGET_COLUMN]
        .agg(count="count", default_rate="mean")
        .reset_index()
    )
    pay_stats = pay_stats[pay_stats["count"] >= 30]
    pay_stats["default_pct"] = pay_stats["default_rate"] * 100
    fig_pay = px.bar(
        pay_stats,
        x=pay_stats["pay_0"].astype(str),
        y="default_pct",
        hover_data={"count": True, "default_pct": ":.2f"},
        color_discrete_sequence=["#1e40af"],
        labels={"x": "Latest Repayment Status (pay_0)", "default_pct": "Actual Default Rate (%)"},
        title="Actual Default Rate by Latest Repayment Status (pay_0)",
    )
    st.plotly_chart(apply_plotly_theme(fig_pay, height=340), use_container_width=True)

with col_r3:
    df_sample = df[["limit_bal", TARGET_COLUMN]].copy()
    df_sample["Outcome"] = df_sample[TARGET_COLUMN].map({0: "Non-Default (0)", 1: "Default (1)"})
    fig_lim = px.histogram(
        df_sample,
        x="limit_bal",
        color="Outcome",
        barmode="overlay",
        histnorm="probability density",
        nbins=40,
        opacity=0.6,
        color_discrete_map={"Non-Default (0)": "#2563eb", "Default (1)": "#dc2626"},
        labels={"limit_bal": "Credit Limit (NT$)"},
        title="Credit Limit Distribution by Actual Default Outcome",
    )
    st.plotly_chart(apply_plotly_theme(fig_lim, height=340), use_container_width=True)

st.caption(
    "Note: Demographic attributes (SEX, EDUCATION, MARRIAGE, AGE) are excluded from the predictive model feature set "
    "and retained solely for fairness auditing (see Model Performance page)."
)
