"""Page 2 — Individual Credit Risk Assessment Form with Live Explanation & SQLite Saving."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from database.db import insert_prediction
from ml.config import FEATURE_DESCRIPTIONS, RISK_COLORS
from ml.predict import predict_single_borrower
from ui_utils import (
    apply_plotly_theme,
    get_cached_model,
    render_educational_banner,
    render_page_header,
    risk_badge_html,
)

PRESETS = {
    "Low-Risk Profile (Example)": {
        "limit_bal": 250000.0,
        "pay_0": -1, "pay_2": -1, "pay_3": -1, "pay_4": -1, "pay_5": -1, "pay_6": -1,
        "bill_amt1": 18000.0, "bill_amt2": 15000.0, "bill_amt3": 12000.0,
        "bill_amt4": 14000.0, "bill_amt5": 11000.0, "bill_amt6": 10000.0,
        "pay_amt1": 18000.0, "pay_amt2": 15000.0, "pay_amt3": 12000.0,
        "pay_amt4": 14000.0, "pay_amt5": 11000.0, "pay_amt6": 10000.0,
    },
    "Moderate-Risk Profile (Example)": {
        "limit_bal": 80000.0,
        "pay_0": 0, "pay_2": 0, "pay_3": 1, "pay_4": 1, "pay_5": 0, "pay_6": 0,
        "bill_amt1": 74000.0, "bill_amt2": 71000.0, "bill_amt3": 68000.0,
        "bill_amt4": 64000.0, "bill_amt5": 60000.0, "bill_amt6": 56000.0,
        "pay_amt1": 2200.0, "pay_amt2": 2000.0, "pay_amt3": 1800.0,
        "pay_amt4": 1500.0, "pay_amt5": 1800.0, "pay_amt6": 1700.0,
    },
    "High-Risk Profile (Example)": {
        "limit_bal": 50000.0,
        "pay_0": 2, "pay_2": 2, "pay_3": 2, "pay_4": 2, "pay_5": 2, "pay_6": 0,
        "bill_amt1": 49500.0, "bill_amt2": 48800.0, "bill_amt3": 47000.0,
        "bill_amt4": 45200.0, "bill_amt5": 43000.0, "bill_amt6": 41000.0,
        "pay_amt1": 0.0, "pay_amt2": 0.0, "pay_amt3": 500.0,
        "pay_amt4": 0.0, "pay_amt5": 1000.0, "pay_amt6": 1500.0,
    },
}

PAY_STATUS_OPTIONS = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
PAY_STATUS_LABELS = {
    -2: "-2 (No Consumption)",
    -1: "-1 (Paid Duly)",
    0: "0 (Revolving Credit)",
    1: "1 (1 mo Delay)",
    2: "2 (2 mo Delay)",
    3: "3 (3 mo Delay)",
    4: "4 (4 mo Delay)",
    5: "5 (5 mo Delay)",
    6: "6 (6 mo Delay)",
    7: "7 (7 mo Delay)",
    8: "8 (8+ mo Delay)",
}

render_page_header(
    "Credit Risk Assessment",
    "Estimate next-month default probability for an individual borrower profile using only non-demographic financial features.",
)
render_educational_banner()

try:
    model_pipeline, metadata = get_cached_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

default_thresholds = metadata.get("risk_thresholds", {"low_risk_max": 0.30, "high_risk_min": 0.55})

def _apply_preset(preset_values: dict[str, float]) -> None:
    """Update both defaults dict and bound widget session_state keys cleanly."""
    st.session_state["assessment_defaults"] = dict(preset_values)
    st.session_state["input_limit_bal"] = float(preset_values["limit_bal"])
    for feat, val in preset_values.items():
        if feat.startswith("pay_") and not feat.startswith("pay_amt"):
            st.session_state[f"input_{feat}"] = int(val)
        elif feat.startswith("bill_amt") or feat.startswith("pay_amt"):
            st.session_state[f"input_{feat}"] = float(val)


# Initialize preset state
if "assessment_defaults" not in st.session_state:
    _apply_preset(PRESETS["Moderate-Risk Profile (Example)"])

st.markdown("**Load an Illustrative Example Profile:**")
pcol1, pcol2, pcol3, pcol4 = st.columns([1.2, 1.3, 1.2, 1.3])
if pcol1.button("Low-Risk Example", use_container_width=True):
    _apply_preset(PRESETS["Low-Risk Profile (Example)"])
    st.rerun()
if pcol2.button("Moderate-Risk Example", use_container_width=True):
    _apply_preset(PRESETS["Moderate-Risk Profile (Example)"])
    st.rerun()
if pcol3.button("High-Risk Example", use_container_width=True):
    _apply_preset(PRESETS["High-Risk Profile (Example)"])
    st.rerun()
if pcol4.button("Reset to Defaults", use_container_width=True):
    _apply_preset(PRESETS["Moderate-Risk Profile (Example)"])
    st.rerun()

defaults = st.session_state["assessment_defaults"]

# Configurable demonstration thresholds
with st.expander("Configurable Risk Category Thresholds (Demonstration Only)", expanded=False):
    st.caption(
        "These cutoffs are derived from validation-set F1 optimization — NOT universal banking standards."
    )
    tc1, tc2 = st.columns(2)
    low_max = tc1.slider(
        "Low Risk Upper Bound (< threshold)",
        min_value=0.05,
        max_value=0.60,
        value=float(default_thresholds["low_risk_max"]),
        step=0.01,
    )
    high_min = tc2.slider(
        "High Risk Lower Bound (≥ threshold)",
        min_value=0.20,
        max_value=0.90,
        value=float(default_thresholds["high_risk_min"]),
        step=0.01,
    )
    if low_max >= high_min:
        st.warning("Low Risk upper bound must be strictly less than High Risk lower bound.")

with st.form("borrower_assessment_form"):
    st.markdown("#### 1. Credit Limit & Repayment History (Last 6 Months)")
    limit_bal = st.number_input(
        "Credit Limit — NT$ (`limit_bal`)",
        min_value=1000.0,
        max_value=10000000.0,
        step=10000.0,
        key="input_limit_bal",
        help=FEATURE_DESCRIPTIONS["limit_bal"],
    )

    rc = st.columns(6)
    pay_inputs = {}
    month_map = [
        ("pay_0", "Sep (Latest)"),
        ("pay_2", "Aug"),
        ("pay_3", "Jul"),
        ("pay_4", "Jun"),
        ("pay_5", "May"),
        ("pay_6", "Apr"),
    ]
    for col_obj, (feat, label) in zip(rc, month_map):
        pay_inputs[feat] = col_obj.selectbox(
            label,
            options=PAY_STATUS_OPTIONS,
            format_func=lambda v: PAY_STATUS_LABELS[v],
            key=f"input_{feat}",
        )

    st.markdown("#### 2. Monthly Bill Statement Amounts (NT$)")
    bc = st.columns(6)
    bill_inputs = {}
    for col_obj, (i, label) in zip(bc, [(1, "Sep"), (2, "Aug"), (3, "Jul"), (4, "Jun"), (5, "May"), (6, "Apr")]):
        feat = f"bill_amt{i}"
        bill_inputs[feat] = col_obj.number_input(
            f"{label} Bill",
            min_value=-1000000.0,
            max_value=10000000.0,
            step=1000.0,
            key=f"input_{feat}",
        )

    st.markdown("#### 3. Previous Monthly Payments Made (NT$)")
    pc = st.columns(6)
    pay_amt_inputs = {}
    for col_obj, (i, label) in zip(pc, [(1, "Sep"), (2, "Aug"), (3, "Jul"), (4, "Jun"), (5, "May"), (6, "Apr")]):
        feat = f"pay_amt{i}"
        pay_amt_inputs[feat] = col_obj.number_input(
            f"{label} Paid",
            min_value=0.0,
            max_value=10000000.0,
            step=500.0,
            key=f"input_{feat}",
        )

    save_to_history = st.checkbox("Save this assessment to SQLite Prediction History (no PII stored)", value=True)
    submitted = st.form_submit_button("Run Credit Risk Assessment", type="primary", use_container_width=True)

if submitted:
    if low_max >= high_min:
        st.error("Please adjust thresholds so that Low Risk < High Risk before running prediction.")
        st.stop()

    record = {"limit_bal": limit_bal, **pay_inputs, **bill_inputs, **pay_amt_inputs}
    try:
        result = predict_single_borrower(
            record=record,
            model_pipeline=model_pipeline,
            metadata=metadata,
            low_risk_max=low_max,
            high_risk_min=high_min,
        )
    except ValueError as exc:
        st.error(f"Input validation failed: {exc}")
        st.stop()

    top_factors = result["explanation"]["top_factors"]
    top_summary = ", ".join(f["label"] for f in top_factors[:3])

    assessment_id = None
    if save_to_history:
        assessment_id = insert_prediction(
            predicted_probability=result["default_probability"],
            risk_category=result["risk_category"],
            model_name=result["model_name"],
            model_version=result["model_version"],
            low_risk_max=result["thresholds"]["low_risk_max"],
            high_risk_min=result["thresholds"]["high_risk_min"],
            source="individual",
            limit_bal=limit_bal,
            pay_0=pay_inputs["pay_0"],
            bill_amt1=bill_inputs["bill_amt1"],
            pay_amt1=pay_amt_inputs["pay_amt1"],
            top_factors_summary=top_summary,
        )

    st.markdown("---")
    st.markdown("### Assessment Result")

    res_left, res_right = st.columns([1.05, 1.35])

    with res_left:
        prob_pct = result["default_probability_pct"]
        cat = result["risk_category"]
        color = RISK_COLORS[cat]

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_pct,
                number={"suffix": "%", "font": {"size": 36, "color": color}},
                title={"text": "Predicted Default Probability", "font": {"size": 15, "color": "#102a43"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": color, "thickness": 0.3},
                    "steps": [
                        {"range": [0, low_max * 100], "color": "#d1fae5"},
                        {"range": [low_max * 100, high_min * 100], "color": "#fef3c7"},
                        {"range": [high_min * 100, 100], "color": "#fee2e2"},
                    ],
                },
            )
        )
        st.plotly_chart(apply_plotly_theme(fig_gauge, height=290), use_container_width=True)

        st.markdown(
            f"""
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:0.75rem; padding:1rem;">
                <div style="margin-bottom:0.5rem;"><strong>Risk Category:</strong> {risk_badge_html(cat)}</div>
                <div style="font-size:0.88rem; color:#334e68; line-height:1.6;">
                    <div><strong>Model Used:</strong> {result['model_name']} (v{result['model_version']})</div>
                    <div><strong>Thresholds:</strong> Low &lt; {low_max:.2f} | Medium [{low_max:.2f}, {high_min:.2f}) | High ≥ {high_min:.2f}</div>
                    <div><strong>Assessment ID:</strong> {assessment_id or 'Not saved'}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with res_right:
        factors_plot = list(reversed(top_factors))
        colors_bar = ["#dc2626" if f["contribution"] > 0 else "#059669" for f in factors_plot]
        fig_exp = go.Figure(
            go.Bar(
                x=[f["contribution"] for f in factors_plot],
                y=[f["label"] for f in factors_plot],
                orientation="h",
                marker_color=colors_bar,
                hovertemplate="<b>%{y}</b><br>Contribution: %{x:.4f}<extra></extra>",
            )
        )
        fig_exp.update_layout(
            title=f"Top Contributing Factors ({result['explanation']['method']})",
            xaxis_title="Contribution (+ increases risk, − reduces risk)",
        )
        st.plotly_chart(apply_plotly_theme(fig_exp, height=340), use_container_width=True)

        st.info(result["explanation"]["summary_text"])

    st.markdown(
        """
        <div class="cg-warn">
            <strong>Important Notice:</strong> This prediction is generated by an educational machine learning
            model trained on historical public data from 2005. It must <strong>not</strong> be treated as an
            actual loan approval, rejection, credit score, or financial advice.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("View Feature Values & Contribution Table"):
        st.dataframe(top_factors, use_container_width=True)
