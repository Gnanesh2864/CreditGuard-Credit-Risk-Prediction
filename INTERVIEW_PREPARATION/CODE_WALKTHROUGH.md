# CreditGuard — Code Walkthrough

This guide walks through every important Python file so you can confidently trace the journey **from raw Excel file → trained model → live prediction → SQLite database**.

## 1. Configuration (`ml/config.py`)
- Defines every directory path relative to `PROJECT_ROOT` (no hardcoded machine paths).
- Separates **19 raw financial input features** (`RAW_FINANCIAL_FEATURES`) from **4 excluded demographic audit columns** (`DEMOGRAPHIC_AUDIT_COLUMNS = ["sex", "education", "marriage", "age"]`).
- Lists the **12 engineered features** (`ENGINEERED_FEATURES`), totaling **31 model features**.
- Stores `RANDOM_SEED = 42`, `TEST_SIZE = 0.20`, `VAL_SIZE = 0.20` (giving 64% / 16% / 20% splits), human-readable labels, descriptions, and risk badge colors.

## 2. Data Acquisition & Cleaning (`ml/data_loader.py`)
- `download_uci_dataset()`: downloads the official UCI zip archive and extracts `default of credit card clients.xls`.
- `load_raw_dataset()`: reads Excel with `header=1` (because UCI row 0 is metadata text) and normalizes columns via `COLUMN_RENAME_MAP`.
- `clean_and_validate_dataset()`:
  - Coerces numeric types, verifies binary `{0, 1}` target, checks positive credit limits.
  - Maps undocumented codes (`education` `{0,5,6}` → `4`, `marriage` `{0}` → `3`) while preserving `*_raw` columns.
  - Logs missing counts, duplicate IDs, identical-feature rows (35 distinct-ID rows kept), negative bill amounts (1,930 credits/overpayments), and IQR outlier bounds.
- Persists `data/processed/credit_default_clean.csv` and `reports/data_quality_report.json`.

## 3. Feature Engineering (`ml/feature_engineering.py`)
- `engineer_features(df)`: computes 12 strictly row-wise ratios and counts:
  - Utilization (`bill_amt / max(limit_bal, 1.0)`, clipped to `[-0.5, 5.0]`)
  - Safe payment-to-bill ratio (`pay_amt / bill_amt` when `bill_amt > 1.0`, else `1.0` if paid / `0.0` if unpaid)
  - 6-month exposure, payment sum, bill trend, net balance change
  - Delinquency indicators (`max_delinquency`, `num_delayed_months`, `severe_delay_count`)
- `FeatureEngineerTransformer`: Scikit-learn `BaseEstimator` + `TransformerMixin` wrapper so the exact same feature math runs inside both training and online inference pipelines.

## 4. Splitting & Preprocessing (`ml/preprocessing.py`)
- `split_dataset(df)`: runs two stratified `train_test_split` calls isolating **test (6,000)** first, then splitting remaining 24,000 into **train (19,200)** and **validation (4,800)**. Separates `audit_*` demographic columns so the model **never sees them**.
- `build_logistic_preprocessor()`: `FeatureEngineerTransformer` → `SimpleImputer(median)` → `StandardScaler()`.
- `build_tree_preprocessor()`: `FeatureEngineerTransformer` → `SimpleImputer(median)` (no scaling needed for trees).

## 5. Training & Model Selection (`ml/train.py`)
- Fits **Logistic Regression** (`C` in `[0.05, 0.2, 1.0]`, `class_weight="balanced"`) using 5-fold Stratified CV on the training set only.
- Fits **Random Forest** (`depth=8/leaf=15` vs `depth=12/leaf=10`, `class_weight="balanced_subsample"`) using 5-fold Stratified CV on the training set only.
- Compares validation performance using weighted ROC-AUC (`0.40`), PR-AUC (`0.35`), and F1 (`0.25`) — **not accuracy alone**.
- Derives demonstration risk thresholds from validation probabilities (`Low < 0.40`, `Medium [0.40, 0.55)`, `High >= 0.55`).
- Evaluates BOTH models **once** on the untouched 6,000-row test set.
- Saves `.joblib` models, JSON reports (`model_comparison.json`, `evaluation_curves.json`, `feature_importance.json`, `fairness_audit.json`), and 8 PNG figures in `reports/figures/`.

## 6. Evaluation & Fairness Audit (`ml/evaluate.py`)
- `compute_classification_metrics()`: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier Score, Confusion Matrix, FPR, FNR.
- `find_optimal_f1_threshold()` & `derive_risk_band_thresholds()`: transparent validation-only threshold selection.
- `compute_curve_data()`: downsampled ROC, PR, and quantile Calibration curves for crisp Plotly rendering.
- `run_fairness_audit()`: computes sample count, actual default rate, predicted high-risk rate, Recall, FPR, and FNR across excluded demographic groups (`sex`, `education`, `marriage`, `age_group`), flagging small samples (`< 50`).

## 7. Explainability (`ml/explain.py`)
- `extract_global_importance()`: extracts Random Forest Gini importance or Logistic Regression standardized coefficients.
- `explain_single_prediction()`: runs `shap.TreeExplainer` on Random Forest (or exact log-odds contributions `w_i * x_i` on Logistic Regression) with a clean fallback if SHAP raises an exception. Always labels explanations as statistical associations, not causality.
- `compute_shap_summary_sample()`: computes mean `|SHAP|` over 250 test borrowers for global ranking.

## 8. Inference & Validation (`ml/predict.py`)
- `validate_borrower_dict()`: enforces presence, numeric finiteness, and sensible domain bounds for all 19 raw financial inputs.
- `predict_single_borrower()`: validates → runs pipeline → classifies risk band → generates local explanation.
- `predict_batch_dataframe()`: normalizes column names (accepts both UCI uppercase and `snake_case`), validates every row, scores valid rows, and explicitly returns `invalid_records` with 1-based row numbers and error reasons (never silently drops rows!).

## 9. SQLite Database (`database/db.py`)
- Pure standard-library `sqlite3` using **100% parameterized SQL queries (`?`)** and an allow-list for `ORDER BY` columns (preventing SQL injection).
- Stores only non-PII assessment metadata (`assessment_id`, timestamp, probability, risk category, model name/version, thresholds, source, 4 key numeric snapshots, top factor summary).

## 10. Streamlit Interface (`app.py`, `ui_utils.py`, `pages/*.py`)
- `app.py`: sets page config, initializes SQLite, injects navy/blue CSS, wires `st.navigation()` across 7 pages.
- `ui_utils.py`: shared Plotly theme, KPI cards, risk badges, educational banner, and `@st.cache_resource` / `@st.cache_data` loaders so models and data load once and run instantaneously.
- `pages/`: 7 focused, readable scripts implementing Overview, Individual Assessment, Model Performance, Explainable AI, Batch Prediction, Prediction History, and About.
