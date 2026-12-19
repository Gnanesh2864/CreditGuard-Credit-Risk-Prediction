"""Page 3 — Model Performance Comparison, Curves, Confusion Matrix & Fairness Audit."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui_utils import (
    apply_plotly_theme,
    get_cached_json,
    render_educational_banner,
    render_page_header,
)

render_page_header(
    "Model Performance & Evaluation",
    "Genuine experimental results comparing Logistic Regression (baseline) and Random Forest on the untouched 6,000-row test set.",
)
render_educational_banner()

comparison = get_cached_json("model_comparison.json")
curves = get_cached_json("evaluation_curves.json")
fairness = get_cached_json("fairness_audit.json")

if not comparison:
    st.error("Evaluation reports not found. Run `python -m ml.train` first.")
    st.stop()

selected = comparison["selected_model_name"]
st.success(f"**Selected Final Model:** {selected} — {comparison['selection_rationale']}")

# Threshold view selector
threshold_mode = st.radio(
    "Metric Evaluation Mode",
    options=["Validation-Tuned F1 Threshold (Recommended)", "Default Threshold (0.50)"],
    horizontal=True,
)
metric_key = "test_metrics_tuned" if "Tuned" in threshold_mode else "test_metrics_default_050"
metrics_map = comparison[metric_key]

rows = []
for name, m in metrics_map.items():
    rows.append(
        {
            "Model": name + (" ★" if name == selected else ""),
            "Threshold": m["threshold"],
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall (Default)": m["recall"],
            "F1-Score": m["f1_score"],
            "ROC-AUC": m["roc_auc"],
            "PR-AUC": m["pr_auc"],
            "Brier Score (↓)": m["brier_score"],
            "FPR": m["false_positive_rate"],
            "FNR": m["false_negative_rate"],
        }
    )

st.markdown("#### Test-Set Comparison Table (Actual Executed Results)")
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.caption(
    "Why isn't accuracy enough? Only ~22.1% of borrowers default. A trivial model predicting 'no default' for everyone "
    "would achieve ~77.9% accuracy while catching 0% of actual defaults. That is why we evaluate ROC-AUC, PR-AUC, Recall, F1, and Brier Score."
)

# Curves Row
col1, col2 = st.columns(2)
model_colors = {"Logistic Regression": "#d97706", "Random Forest": "#2563eb"}

with col1:
    fig_roc = go.Figure()
    for name, cdata in curves.items():
        auc_val = metrics_map[name]["roc_auc"]
        fig_roc.add_trace(
            go.Scatter(
                x=cdata["roc"]["fpr"],
                y=cdata["roc"]["tpr"],
                mode="lines",
                name=f"{name} (AUC = {auc_val:.4f})",
                line=dict(width=2.5, color=model_colors.get(name, "#102a43")),
            )
        )
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines", name="Random Chance (0.5000)",
            line=dict(dash="dash", color="#94a3b8", width=1.5),
        )
    )
    fig_roc.update_layout(
        title="ROC Curve Comparison (Test Set)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate (Recall)",
        legend=dict(yanchor="bottom", y=0.04, xanchor="right", x=0.98),
    )
    st.plotly_chart(apply_plotly_theme(fig_roc, height=370), use_container_width=True)

with col2:
    fig_pr = go.Figure()
    baseline = next(iter(curves.values()))["pr"]["baseline"]
    for name, cdata in curves.items():
        ap_val = metrics_map[name]["pr_auc"]
        fig_pr.add_trace(
            go.Scatter(
                x=cdata["pr"]["recall"],
                y=cdata["pr"]["precision"],
                mode="lines",
                name=f"{name} (PR-AUC = {ap_val:.4f})",
                line=dict(width=2.5, color=model_colors.get(name, "#102a43")),
            )
        )
    fig_pr.add_hline(y=baseline, line_dash="dash", line_color="#94a3b8", annotation_text=f"Baseline ({baseline:.3f})")
    fig_pr.update_layout(
        title="Precision-Recall Curve Comparison (Test Set)",
        xaxis_title="Recall (Default Class)",
        yaxis_title="Precision (Default Class)",
        legend=dict(yanchor="top", y=0.98, xanchor="right", x=0.98),
    )
    st.plotly_chart(apply_plotly_theme(fig_pr, height=370), use_container_width=True)

# Confusion Matrices + Calibration
col3, col4 = st.columns(2)

with col3:
    cm_choice = st.selectbox("Inspect Confusion Matrix for:", list(metrics_map.keys()), index=list(metrics_map.keys()).index(selected))
    cm = metrics_map[cm_choice]["confusion_matrix"]
    z = [[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]]
    text_labels = [
        [f"TP: {cm['tp']:,}<br>(Caught Default)", f"FN: {cm['fn']:,}<br>(Missed Default)"],
        [f"FP: {cm['fp']:,}<br>(False Alarm)", f"TN: {cm['tn']:,}<br>(Correct Non-Default)"],
    ]
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Default", "Predicted Non-Default"],
            y=["Actual Default", "Actual Non-Default"],
            colorscale="Blues",
            text=text_labels,
            texttemplate="%{text}",
            showscale=False,
        )
    )
    fig_cm.update_layout(
        title=f"Confusion Matrix — {cm_choice} (t = {metrics_map[cm_choice]['threshold']:.2f})",
    )
    st.plotly_chart(apply_plotly_theme(fig_cm, height=340), use_container_width=True)

with col4:
    fig_cal = go.Figure()
    for name, cdata in curves.items():
        brier = metrics_map[name]["brier_score"]
        fig_cal.add_trace(
            go.Scatter(
                x=cdata["calibration"]["mean_predicted_prob"],
                y=cdata["calibration"]["fraction_of_positives"],
                mode="lines+markers",
                name=f"{name} (Brier = {brier:.4f})",
                line=dict(width=2.2, color=model_colors.get(name, "#102a43")),
            )
        )
    fig_cal.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines", name="Perfect Calibration",
            line=dict(dash="dash", color="#94a3b8", width=1.5),
        )
    )
    fig_cal.update_layout(
        title="Probability Calibration Curve (Test Set)",
        xaxis_title="Mean Predicted Probability",
        yaxis_title="Observed Default Fraction",
    )
    st.plotly_chart(apply_plotly_theme(fig_cal, height=370), use_container_width=True)

# ------------------------------------------------------------------
# Cross-Validation Summary & Fairness Audit
# ------------------------------------------------------------------
with st.expander("5-Fold Stratified Cross-Validation Results (Training Set Only)", expanded=False):
    cv_rows = []
    for model_name, cfg_map in comparison.get("cv_results", {}).items():
        for cfg_label, stats in cfg_map.items():
            cv_rows.append(
                {
                    "Model": model_name,
                    "Configuration": cfg_label,
                    "Mean 5-Fold ROC-AUC": stats["mean_roc_auc"],
                    "Std Dev": stats["std_roc_auc"],
                }
            )
    st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("### Demographic Fairness Audit (Attributes Excluded from Model Inputs)")
if fairness:
    st.markdown(
        f"""
        <div class="cg-warn">
            <strong>Responsible AI Note:</strong> Sensitive demographic attributes (<code>sex</code>, <code>education</code>,
            <code>marriage</code>, <code>age</code>) were <strong>excluded</strong> from predictive model training.
            Excluding them does <em>not</em> guarantee fairness because financial features can still act as proxies.
            Evaluated on the test set at threshold <strong>{fairness['threshold_evaluated']:.2f}</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )
    group_key = st.selectbox(
        "Audit Group Dimension",
        options=list(fairness["groups"].keys()),
        format_func=lambda k: {"sex": "Sex", "education": "Education", "marriage": "Marriage", "age_group": "Age Group"}.get(k, k),
    )
    audit_df = pd.DataFrame(fairness["groups"][group_key])
    st.dataframe(audit_df, use_container_width=True, hide_index=True)
    if audit_df["small_sample_warning"].any():
        st.warning("One or more groups have fewer than 50 test samples; interpret their rates cautiously.")
