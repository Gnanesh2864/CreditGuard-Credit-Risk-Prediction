"""CreditGuard — Streamlit Multi-Page Application Entrypoint."""

from __future__ import annotations

import streamlit as st

from database.db import init_db
from ui_utils import get_cached_json, inject_custom_css

st.set_page_config(
    page_title="CreditGuard — Credit Risk Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ensure SQLite schema exists on startup (zero manual configuration required)
init_db()
inject_custom_css()

# Sidebar branding & quick context
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.4rem 0 0.8rem 0; border-bottom: 1px solid rgba(226,232,240,0.18); margin-bottom: 0.75rem;">
            <div style="font-size: 1.25rem; font-weight: 700; color: #ffffff; letter-spacing: -0.01em;">
                🛡️ CreditGuard
            </div>
            <div style="font-size: 0.78rem; color: #94a3b8; margin-top: 0.15rem;">
                Credit Risk & Default Prediction
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

pages = [
    st.Page("pages/overview.py", title="Overview Dashboard", icon="📊", default=True),
    st.Page("pages/risk_assessment.py", title="Credit Risk Assessment", icon="🧮"),
    st.Page("pages/model_performance.py", title="Model Performance", icon="📈"),
    st.Page("pages/explainable_ai.py", title="Explainable AI", icon="🔍"),
    st.Page("pages/batch_prediction.py", title="Batch Prediction", icon="📂"),
    st.Page("pages/prediction_history.py", title="Prediction History", icon="🗂️"),
    st.Page("pages/about.py", title="About the Project", icon="ℹ️"),
]

nav = st.navigation(pages)

with st.sidebar:
    comparison = get_cached_json("model_comparison.json")
    selected_model = comparison.get("selected_model_name", "Not trained")
    thresholds = comparison.get("risk_thresholds", {})
    st.markdown("---")
    st.markdown(
        f"""
        <div style="font-size: 0.76rem; color: #cbd5e1; line-height: 1.55;">
            <div><strong>Active Model:</strong> {selected_model}</div>
            <div><strong>Dataset:</strong> UCI Credit Card (30k)</div>
            <div><strong>Risk Bands:</strong><br/>
                Low &lt; {thresholds.get('low_risk_max', 0.30):.2f} ·
                High ≥ {thresholds.get('high_risk_min', 0.55):.2f}
            </div>
            <div style="margin-top:0.6rem; color:#94a3b8;">
                Educational prototype only.<br/>Not real banking advice.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

nav.run()
