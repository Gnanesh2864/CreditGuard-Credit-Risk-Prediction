# CreditGuard — Project Pitch (Spoken Interview Scripts)

## 1. 30-Second Elevator Pitch
> "I built **CreditGuard**, an end-to-end credit risk assessment and loan default prediction system using Python, Scikit-learn, SHAP, SQLite, and Streamlit. Using 30,000 real borrower records from the UCI Default of Credit Card Clients dataset, I engineered 12 financial risk features, excluded demographic attributes from modeling, and compared Logistic Regression against Random Forest with zero data leakage. On an untouched 6,000-row test set, Random Forest achieved 0.7791 ROC-AUC and 0.5562 PR-AUC, separating Low Risk borrowers at 10.8% observed default from High Risk borrowers at 51.4%. The app provides interactive scoring, batch CSV validation, SHAP explanations, fairness auditing, and SQLite prediction history."

## 2. 2-Minute Project Explanation
> "CreditGuard is an educational decision-support platform designed to demonstrate how machine learning estimates Probability of Default — the PD component of expected credit loss.
>
> I started with the UCI Default of Credit Card Clients dataset of 30,000 borrowers, where 22.12% defaulted the following month. Because of that 3.5-to-1 class imbalance, accuracy alone is misleading — predicting 'no default' for everyone already gets 77.9% accuracy while catching zero defaults.
>
> To prevent data leakage and keep scoring realistic, I used a stratified 64/16/20 train/validation/test split, excluded demographic columns (`sex`, `education`, `marriage`, `age`) from the model inputs, and wrapped all preprocessing inside Scikit-learn pipelines. I engineered 12 row-wise financial features such as credit utilization, payment-to-bill ratios, and severe delinquency counts.
>
> I trained two intentionally interpretable models: Logistic Regression as a linear baseline and Random Forest as a nonlinear ensemble, tuning both with 5-fold Stratified Cross-Validation. Random Forest won on validation ROC-AUC, PR-AUC, F1, and Brier calibration, so I selected it and derived Low/Medium/High demonstration thresholds from validation probabilities. On the untouched 6,000-row test set, Random Forest reached 0.7791 ROC-AUC, 0.5562 PR-AUC, and 57.4% default recall, outperforming Logistic Regression's 0.7570 ROC-AUC and 51.5% recall despite nearly identical accuracy (~78.6%).
>
> Finally, I packaged everything into a 7-page Streamlit dashboard featuring SHAP TreeExplainer individual explanations, batch CSV validation that flags invalid rows without silently dropping them, SQLite assessment history, and a post-training fairness audit across excluded demographic groups."

## 3. 5-Minute Detailed Walkthrough Structure
1. **Problem framing (30s):** Define default risk, PD in $EL = PD \times LGD \times EAD$, and the asymmetric cost of false negatives vs false positives.
2. **Dataset & cleaning (45s):** Explain why UCI was used as the documented fallback (no Kaggle credentials), zero NaNs, 345 undocumented education codes mapped to 'others', 54 marriage codes mapped to 'others', 1,930 legitimate negative bill statements kept, and 35 identical-feature rows with distinct IDs documented.
3. **Feature engineering & leakage control (60s):** Walk through utilization ratios, safe payment-to-bill division when `bill <= 0`, delinquency counts, strict row-wise computation, and isolating demographic columns strictly for fairness auditing.
4. **Modeling & evaluation (75s):** Explain Logistic Regression (`C=0.2`, standardized, `class_weight="balanced"`) vs Random Forest (`200` trees, `max_depth=8`, `min_samples_leaf=15`, `class_weight="balanced_subsample"`), 5-fold Stratified CV, why `depth=8` beat `depth=12`, why accuracy failed to differentiate models (78.55% vs 78.58%), and the actual test-set confusion matrix (`TP=762`, `FN=565`, `FP=720`, `TN=3,953`).
5. **Explainability & Fairness (45s):** Note SHAP TreeExplainer ranked `max_delinquency`, `severe_delay_count`, `pay_0`, and `num_delayed_months` as the top 4 features — validating the engineered features. Mention proxy-bias caution from the fairness audit (e.g., education 'Others' and marriage 'Others' have smaller sample sizes and higher FNR).
6. **Application & QA (45s):** Mention the 7-page Streamlit UI, strict batch CSV validation, parameterized SQLite history, 16 passing Pytest tests, and transparent limitations.

## 4. Technical Choice Justifications
- **Why Streamlit instead of React + FastAPI?** Faster to inspect, easier for a student to explain end-to-end, zero infrastructure overhead, full interactive Plotly visualizations.
- **Why only Logistic Regression and Random Forest?** Clean linear-vs-nonlinear comparison where every mathematical principle (sigmoid, L2 regularization, Gini split, bagging) can be defended rigorously in an interview.
- **Why SQLite?** Zero-configuration local persistence with standard SQL and parameterized queries, sufficient for a single-user educational prototype.
- **Why exclude demographics?** Responsible AI discipline — avoid direct reliance on protected characteristics, while auditing post-training to highlight proxy bias rather than pretending bias disappears.

## 5. Limitations & Future Improvements
- **Limitations:** Single-market 2005 historical data; missing key underwriting factors (income, employment, external bureau scores); educational thresholds rather than profit-optimized cost matrices; static snapshot model without drift monitoring.
- **Future improvements:** Test on newer multi-product datasets with income/DTI; apply probability calibration (Platt/Isotonic scaling); replace F1 threshold tuning with a bank-specific expected-loss cost matrix; add drift monitoring (PSI) and fairness-aware post-processing.
