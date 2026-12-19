# CreditGuard — Resume Bullets (Strictly Factual & Verified)

All numbers below come **directly** from actual executed CreditGuard experiments on the UCI Default of Credit Card Clients dataset (30,000 rows; 6,000-row untouched test set). Zero fabricated metrics or business claims.

## 1. Concise Version
- Built **CreditGuard**, an end-to-end credit risk prediction platform using Python, Scikit-learn, SHAP, SQLite, and Streamlit on the UCI Default of Credit Card Clients dataset (30,000 records), achieving **0.7791 ROC-AUC**, **0.5562 PR-AUC**, and **57.4% default recall** with Random Forest on a held-out 6,000-row test set.

## 2. Technical Version
- Designed and tested **CreditGuard** (Python 3.12, Pandas, Scikit-learn, Plotly, SHAP, SQLite, Pytest), implementing a leakage-free stratified 64/16/20 split, 12 row-wise engineered credit features, and 5-fold CV tuning comparing Logistic Regression (ROC-AUC 0.7570, PR-AUC 0.5216, Brier 0.1883) vs. Random Forest (ROC-AUC 0.7791, PR-AUC 0.5562, Brier 0.1755) with 16 passing automated tests.
- Built a 7-page Streamlit dashboard supporting SHAP TreeExplainer local explanations, validated batch CSV scoring (explicitly flagging invalid rows), parameterized SQLite prediction history (no PII), and post-training fairness auditing across excluded demographic groups.

## 3. Finance / Banking-Oriented Version
- Developed **CreditGuard**, a Probability of Default (PD) educational decision-support tool on 30,000 credit card accounts (22.12% default rate), engineering utilization, payment-to-bill, and delinquency indicators that ranked among the top 4 SHAP predictors and separated Low Risk (10.75% observed default) from High Risk (51.42% observed default) test segments.
- Applied imbalance-aware evaluation (ROC-AUC, PR-AUC, Recall, F1, Brier calibration) and validation-derived risk thresholds, documenting model limitations, false-positive/false-negative credit tradeoffs, and proxy-bias findings via demographic fairness auditing without using protected attributes as model inputs.
