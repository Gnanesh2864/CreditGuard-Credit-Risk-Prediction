"""Page 7 — About the Project, Methodology, Limitations & Responsible AI."""

from __future__ import annotations

import streamlit as st

from ui_utils import get_cached_json, get_cached_quality_report, render_page_header

render_page_header(
    "About CreditGuard",
    "Project objective, dataset documentation, machine learning methodology, limitations, and responsible AI considerations.",
)

quality = get_cached_quality_report()
comparison = get_cached_json("model_comparison.json")

st.markdown("### 1. Project Objective")
st.write(
    "**CreditGuard** is an educational credit risk assessment and loan default prediction system "
    "designed to demonstrate how statistical analysis, supervised machine learning, explainable AI, "
    "and financial dashboards work together as a decision-support tool. "
    "It is **not** intended to replace professional bank underwriting, credit bureaus, or regulatory frameworks."
)

col1, col2 = st.columns(2)
with col1:
    st.markdown("### 2. Dataset Source & Target Definition")
    st.markdown(
        f"""
        - **Dataset Used:** {quality['dataset_name']} (UCI ID: {quality['dataset_id']})
        - **Source:** [{quality['source_url']}]({quality['source_url']})
        - **License:** {quality['license']}
        - **Rows / Columns:** {quality['cleaned_rows']:,} borrowers, 23 original features + binary target
        - **Target (`default_payment_next_month`):** `1` = defaulted next month (October 2005), `0` = did not default
        - **Observed Default Rate:** {quality['target_distribution']['default_rate_pct']:.2f}% ({quality['target_distribution']['default_1']:,} defaults)
        - **Fallback Note:** {quality['primary_dataset_fallback_reason']}
        """
    )

with col2:
    st.markdown("### 3. Technology Stack (Intentionally Simple)")
    st.markdown(
        """
        - **Language:** Python 3.12 (macOS Apple Silicon compatible, no GPU required)
        - **Data Processing:** Pandas, NumPy
        - **Machine Learning:** Scikit-learn (Logistic Regression & Random Forest)
        - **Explainable AI:** SHAP TreeExplainer + Feature Importance / Coefficients
        - **Visualization:** Plotly & Matplotlib/Seaborn (EDA reports)
        - **Dashboard UI:** Streamlit
        - **Database:** SQLite (parameterized queries, no PII stored)
        - **Testing:** Pytest
        """
    )

st.markdown("### 4. Machine Learning & Evaluation Methodology")
st.markdown(
    f"""
    - **Feature Set:** 19 raw financial features (`limit_bal`, 6 monthly repayment status codes `pay_0`–`pay_6`,
      6 bill amounts `bill_amt1`–`bill_amt6`, 6 payment amounts `pay_amt1`–`pay_amt6`) plus **12 engineered
      row-wise financial ratios** (credit utilization, payment-to-bill ratios, delinquency counts, 6-month balance trend).
    - **Leakage Prevention:** All feature engineering is strictly row-wise. Preprocessing (median imputation and
      StandardScaler for Logistic Regression) is wrapped inside Scikit-learn `Pipeline` objects fit only on training folds.
    - **Stratified Split:** 64% Train (19,200) / 16% Validation (4,800) / 20% Untouched Test (6,000).
    - **Models Compared:**
      1. **Logistic Regression** (interpretable baseline, `class_weight="balanced"`, tuned via 5-fold Stratified CV)
      2. **Random Forest** (nonlinear ensemble, `class_weight="balanced_subsample"`, tuned via 5-fold Stratified CV)
    - **Selected Model:** **{comparison.get('selected_model_name', 'N/A')}** — chosen using validation ROC-AUC, PR-AUC, F1,
      and probability calibration (Brier score), not raw accuracy alone.
    - **Risk Bands (Educational Thresholds):** Low Risk (`p < {comparison.get('risk_thresholds', {}).get('low_risk_max', 0.40):.2f}`),
      Medium Risk, High Risk (`p ≥ {comparison.get('risk_thresholds', {}).get('high_risk_min', 0.55):.2f}`), derived from validation data.
    """
)

st.markdown("### 5. Limitations & Responsible AI Considerations")
st.markdown(
    """
    1. **Historical Data (2005, Single Market):** Patterns from Taiwanese credit card accounts in 2005 will not
       generalize directly to modern lending portfolios, other countries, or different loan products (mortgages, auto loans).
    2. **Dataset Bias & Proxy Discrimination:** Sensitive demographic attributes (`sex`, `education`, `marriage`, `age`)
       are **excluded** from model inputs and used only in our fairness audit. However, removing sensitive columns does
       *not* guarantee fairness because financial variables (such as credit limit) can correlate with demographic factors.
    3. **False Positives vs. False Negatives:**
       - A **false negative** (predicting Low Risk when a borrower defaults) exposes a lender to financial credit loss.
       - A **false positive** (flagging a reliable borrower as High Risk) could unfairly restrict access to credit.
    4. **Class Imbalance & Threshold Sensitivity:** Only ~22.1% of borrowers default, so classification metrics depend
       heavily on the chosen probability threshold.
    5. **Association vs. Causation:** SHAP values and feature importances explain *model behavior*, not causal effects.
    6. **No Regulatory Compliance Claim:** This project is purely educational and makes no claims of Basel, ECOA, GDPR,
       SR 11-7, or other regulatory compliance.
    """
)

st.markdown("### 6. Citation")
st.info(quality["citation"])
