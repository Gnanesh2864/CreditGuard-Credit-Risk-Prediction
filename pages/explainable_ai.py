"""Page 4 — Explainable AI (Global Importance, SHAP Summary & Individual Prediction Explorer)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml.config import TARGET_COLUMN
from ml.explain import explain_single_prediction
from ml.predict import classify_risk
from ui_utils import (
    apply_plotly_theme,
    get_cached_dataset,
    get_cached_json,
    get_cached_model,
    render_educational_banner,
    render_page_header,
    risk_badge_html,
)

render_page_header(
    "Explainable AI (Model Interpretability)",
    "Understand which financial signals drive CreditGuard's predictions globally and for individual borrowers.",
)
render_educational_banner()

importance = get_cached_json("feature_importance.json")
if not importance:
    st.error("Explainability report not found. Run `python -m ml.train` first.")
    st.stop()

st.markdown(
    """
    <div class="cg-warn">
        <strong>Association, Not Causation:</strong> Feature importance and SHAP values describe how the
        model relies on inputs statistically to predict default risk. They do <strong>not</strong> prove
        that changing a single feature would cause or prevent a real-world default.
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Section 1: Global Feature Importance Comparison
# ------------------------------------------------------------------
st.markdown("### 1. Global Feature Importance")
view_option = st.radio(
    "Select Explanation View",
    options=[
        f"SHAP Summary ({importance['shap_summary'].get('method', 'SHAP')})",
        "Random Forest — Gini Importance",
        "Logistic Regression — Standardized Coefficients",
    ],
    horizontal=True,
)

top_k = st.slider("Number of Top Features to Show", min_value=5, max_value=25, value=12)

if view_option.startswith("SHAP"):
    shap_feats = importance["shap_summary"].get("features", [])[:top_k][::-1]
    fig = go.Figure(
        go.Bar(
            x=[f["mean_abs_impact"] for f in shap_feats],
            y=[f["label"] for f in shap_feats],
            orientation="h",
            marker_color="#2563eb",
        )
    )
    fig.update_layout(
        title=f"Top {top_k} Features by Mean |SHAP Impact| (n = {importance['shap_summary'].get('sample_size', 0)} test samples)",
        xaxis_title="Mean Absolute Impact on Predicted Risk",
    )
    st.plotly_chart(apply_plotly_theme(fig, height=440), use_container_width=True)
    st.caption(
        "**Plain-English explanation:** Longer bars mean that changing this feature across different borrowers "
        "causes larger swings in the model's predicted default risk."
    )
elif view_option.startswith("Random Forest"):
    rf_feats = importance["random_forest"][:top_k][::-1]
    fig = go.Figure(
        go.Bar(
            x=[f["importance"] for f in rf_feats],
            y=[f["label"] for f in rf_feats],
            orientation="h",
            marker_color="#1d4ed8",
        )
    )
    fig.update_layout(
        title=f"Top {top_k} Features — Random Forest Gini Importance",
        xaxis_title="Relative Reduction in Node Impurity (sums to 1.0)",
    )
    st.plotly_chart(apply_plotly_theme(fig, height=440), use_container_width=True)
    st.caption(
        "**Plain-English explanation:** Shows which features the Random Forest trees split on most effectively "
        "to separate defaulters from non-defaulters."
    )
else:
    lr_feats = importance["logistic_regression"][:top_k][::-1]
    colors = ["#dc2626" if f["signed_value"] > 0 else "#059669" for f in lr_feats]
    fig = go.Figure(
        go.Bar(
            x=[f["signed_value"] for f in lr_feats],
            y=[f["label"] for f in lr_feats],
            orientation="h",
            marker_color=colors,
        )
    )
    fig.update_layout(
        title=f"Top {top_k} Features — Logistic Regression Standardized Coefficients",
        xaxis_title="Signed Coefficient (+ higher log-odds of default, − lower log-odds)",
    )
    st.plotly_chart(apply_plotly_theme(fig, height=440), use_container_width=True)
    st.caption(
        "**Plain-English explanation:** Red bars increase predicted default odds as the feature grows; "
        "green bars decrease predicted default odds. Because inputs are standardized, magnitudes are directly comparable."
    )

# ------------------------------------------------------------------
# Section 2: Interactive Individual Prediction Explanation Explorer
# ------------------------------------------------------------------
st.markdown("---")
st.markdown("### 2. Individual Prediction Explanation Explorer")
st.caption("Inspect how the model explains any real borrower record from the cleaned UCI dataset.")

df = get_cached_dataset()
model_pipeline, metadata = get_cached_model()
thresholds = metadata.get("risk_thresholds", {"low_risk_max": 0.30, "high_risk_min": 0.55})

row_choice = st.number_input(
    "Select Dataset Row Index (0 to 29,999)",
    min_value=0,
    max_value=int(len(df) - 1),
    value=13,
    step=1,
)

raw_feats = metadata["raw_features"]
sample_row = df.iloc[[int(row_choice)]][raw_feats]
actual_label = int(df.iloc[int(row_choice)][TARGET_COLUMN])
prob = float(model_pipeline.predict_proba(sample_row)[0, 1])
risk_cat = classify_risk(prob, thresholds["low_risk_max"], thresholds["high_risk_min"])
explanation = explain_single_prediction(model_pipeline, sample_row, top_n=10)

mc1, mc2, mc3 = st.columns(3)
mc1.metric("Predicted Default Probability", f"{prob*100:.2f}%")
mc2.metric("Actual Historical Outcome", "Default (1)" if actual_label == 1 else "Non-Default (0)")
with mc3:
    st.markdown(
        f"""
        <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:0.75rem; padding:0.9rem 1rem; height:100%;">
            <div style="font-size:0.78rem; color:#627d98; font-weight:600; margin-bottom:0.35rem;">PREDICTED RISK BAND</div>
            {risk_badge_html(risk_cat)}
        </div>
        """,
        unsafe_allow_html=True,
    )

factors = list(reversed(explanation["top_factors"]))
fig_ind = go.Figure(
    go.Bar(
        x=[f["contribution"] for f in factors],
        y=[f["label"] for f in factors],
        orientation="h",
        marker_color=["#dc2626" if f["contribution"] > 0 else "#059669" for f in factors],
    )
)
fig_ind.update_layout(
    title=f"Local Explanation for Row #{int(row_choice)} ({explanation['method']})",
    xaxis_title="Contribution (+ increases predicted risk, − reduces predicted risk)",
)
st.plotly_chart(apply_plotly_theme(fig_ind, height=380), use_container_width=True)
st.info(explanation["summary_text"])

with st.expander("View Factor Contribution Details"):
    st.dataframe(pd.DataFrame(explanation["top_factors"]), use_container_width=True, hide_index=True)
