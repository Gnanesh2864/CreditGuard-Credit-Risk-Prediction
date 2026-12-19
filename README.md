# CreditGuard — Credit Risk & Loan Default Prediction System

![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)
![Scikit-learn 1.10.0](https://img.shields.io/badge/Scikit--learn-1.10.0-F7931E.svg)
![Streamlit 1.68.0](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B.svg)
![SHAP 0.54.1](https://img.shields.io/badge/Explainability-SHAP-6f42c1.svg)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57.svg)
![Tests](https://img.shields.io/badge/Pytest-16%20Passed-success.svg)

An explainable machine learning application for **next-month credit-card default risk prediction** using **Python, Scikit-learn, Random Forest, Logistic Regression, SHAP, SQLite, Plotly, and Streamlit**.

> **Educational Disclaimer:** CreditGuard is an educational decision-support prototype trained on historical public data (**UCI Default of Credit Card Clients**, Taiwan, 2005). It does **not** perform real bank underwriting, issue loan approvals/rejections, or guarantee outcomes, and makes no claim of regulatory compliance.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Credit-Risk Problem Statement](#credit-risk-problem-statement)
3. [Key Features](#key-features)
4. [Technology Stack](#technology-stack)
5. [Project Architecture](#project-architecture)
6. [Directory Structure](#directory-structure)
7. [Dataset Description](#dataset-description)
8. [Data Preprocessing & Feature Engineering](#data-preprocessing--feature-engineering)
9. [Machine Learning Methodology](#machine-learning-methodology)
10. [Model Comparison & Actual Results](#model-comparison--actual-results)
11. [SHAP Explainability](#shap-explainability)
12. [Fairness Audit & Limitations](#fairness-audit--limitations)
13. [Visual Reports](#visual-reports)
14. [Installation & Quick Start](#installation--quick-start)
15. [Running Tests](#running-tests)
16. [Documentation & Interview Preparation](#documentation--interview-preparation)
17. [Dataset Attribution & License](#dataset-attribution--license)

---

## Project Overview
CreditGuard demonstrates an end-to-end, leakage-free **Probability of Default (PD)** modeling workflow paired with an interactive 7-page Streamlit dashboard. Every design choice prioritizes **mathematical correctness, explainability, reproducibility, and responsible AI practices**.

The repository ships with pre-trained serialized model pipelines (`models/*.joblib`, ~11.6 MB total) pinned to exact dependency versions (`scikit-learn==1.10.0`), so you can launch the dashboard immediately after cloning without retraining.

---

## Credit-Risk Problem Statement
In consumer credit lending, institutions estimate expected credit loss as:

$$EL = PD \times LGD \times EAD$$

- **PD (Probability of Default):** Likelihood that a borrower fails to repay next month *(modeled by CreditGuard)*.
- **LGD (Loss Given Default):** Share of balance lost if default occurs.
- **EAD (Exposure at Default):** Outstanding balance at default.

The task solved here is **binary classification of next-month credit-card payment default** using the **UCI Default of Credit Card Clients** dataset (Taiwan, 2005 — **not** an Indian loan-default dataset). Because only **22.12%** of accounts default, predicting "no default" for everyone would achieve **77.88% accuracy** while missing 100% of defaults. CreditGuard therefore emphasizes imbalance-aware metrics (**ROC-AUC, PR-AUC, Recall, F1, and Brier Score**) rather than accuracy alone.

---

## Key Features
- **Overview Dashboard** — Clearly separates actual dataset statistics from model-generated test-set predictions, with interactive Plotly charts.
- **Individual Credit Risk Assessment** — Validated form for all 19 raw financial inputs, Low/Moderate/High illustrative presets, configurable threshold sliders, probability gauge, local SHAP explanation, and optional SQLite saving.
- **Model Performance** — Side-by-side Logistic Regression vs. Random Forest comparison (both default `0.50` and validation-tuned thresholds), 5-fold CV table, interactive ROC, Precision-Recall, and Calibration curves, Confusion Matrix heatmap, and demographic Fairness Audit.
- **Explainable AI** — Global SHAP `TreeExplainer` mean `|impact|`, Random Forest Gini importance, Logistic Regression standardized coefficients, and an interactive row-level explanation explorer.
- **Batch CSV Prediction** — Upload CSVs up to 5,000 rows, download a 20-row sample template, validate every row, explicitly report invalid rows with reasons (never silently dropped), inspect risk distribution, and download scored results.
- **Prediction History** — Local SQLite storage using 100% parameterized queries (no personal identifiers stored), supporting filtering, sorting, CSV export, and single-record deletion.
- **About the Project** — Full dataset provenance, methodology, limitations, and responsible AI notes.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python `3.12` (CPU only, macOS Apple Silicon & Linux compatible) |
| Data Processing | `pandas==3.1.2`, `numpy==2.5.5`, `scipy==1.18.1` |
| Machine Learning | `scikit-learn==1.10.0`, `joblib==1.6.0` |
| Explainable AI | `shap==0.54.1` (`TreeExplainer`) + Feature Importance / Coefficients |
| Visualization | `plotly==7.2.0` (interactive UI), `matplotlib==3.11.2`, `seaborn==0.13.2` |
| Dashboard | `streamlit==1.68.0` |
| Database | SQLite (Python standard library `sqlite3`) |
| Notebooks | `nbformat`, `nbconvert`, `ipykernel` |
| Testing | `pytest==9.2.0`, `pytest-cov==7.1.0` |

---

## Project Architecture

```mermaid
flowchart LR
    A["UCI Credit Card Dataset\n(30,000 Borrowers, .xls)"] --> B["Validation & Cleaning\nml/data_loader.py"]
    B --> C["Stratified Split\n64% Train / 16% Val / 20% Test"]
    C --> D["Row-Wise Feature Engineering\n19 Raw -> 31 Features"]
    D --> E["Scikit-learn Pipelines\nLogistic Regression & Random Forest"]
    E --> F["Evaluation, SHAP & Fairness Audit\nml/evaluate.py, ml/explain.py"]
    F --> G["Saved Models & Reports\nmodels/, reports/"]
    G --> H["Streamlit Dashboard\napp.py + 7 pages/"]
    H --> I["SQLite History\n(non-PII local DB)"]
```

---

## Directory Structure

```text
CreditGuard-Credit-Risk-Prediction/
├── app.py                        # Streamlit entrypoint & navigation
├── ui_utils.py                   # Shared CSS, Plotly theme, KPI cards, caching
├── requirements.txt              # Exact pinned dependencies (scikit-learn==1.10.0)
├── pytest.ini                    # Pytest configuration
├── setup.sh / start.sh / stop.sh # Local lifecycle helper scripts
├── .env.example                  # Safe configuration template
├── .streamlit/config.toml        # Navy/blue FinTech theme config
├── ml/
│   ├── config.py                 # Feature definitions, paths, seed (42)
│   ├── data_loader.py            # Legitimate UCI download, cleaning & quality report
│   ├── feature_engineering.py    # 12 zero-leakage row-wise financial ratios
│   ├── preprocessing.py          # Stratified 64/16/20 split & sklearn pipelines
│   ├── train.py                  # 5-fold CV tuning, model selection, exports
│   ├── evaluate.py               # Metrics, curves, thresholds & fairness audit
│   ├── explain.py                # Gini, coefficients & SHAP TreeExplainer
│   └── predict.py                # Strict input validation, single & batch scoring
├── pages/                        # 7 modular Streamlit pages
│   ├── overview.py
│   ├── risk_assessment.py
│   ├── model_performance.py
│   ├── explainable_ai.py
│   ├── batch_prediction.py
│   ├── prediction_history.py
│   └── about.py
├── database/
│   ├── db.py                     # Parameterized SQLite CRUD layer
│   └── models.py                 # PredictionRecord dataclass
├── models/                       # Pre-trained serialized pipelines (~11.6 MB)
│   ├── final_model.joblib
│   ├── random_forest.joblib
│   ├── logistic_regression.joblib
│   └── model_metadata.json
├── reports/                      # Real evaluation JSONs & 8 PNG figures
│   ├── data_quality_report.json
│   ├── model_comparison.json
│   ├── evaluation_curves.json
│   ├── feature_importance.json
│   ├── fairness_audit.json
│   └── figures/
├── notebooks/
│   └── credit_risk_eda.ipynb     # Executed EDA notebook with saved outputs
├── scripts/
│   └── download_dataset.py       # Standalone UCI dataset acquisition script
├── tests/                        # 16 automated Pytest tests
│   ├── test_data_processing.py
│   ├── test_ml_models.py
│   └── test_app_and_db.py
├── INTERVIEW_PREPARATION/        # 10 structured study & interview guides
├── PROJECT_COMPLETION_REPORT.md
└── README.md
```

*(Note: `.venv/`, local `.db` runtime files, `.pids/`, `.env`, and downloaded raw/processed datasets under `data/` are excluded via `.gitignore`. Data auto-downloads cleanly when running `setup.sh`, `scripts/download_dataset.py`, or opening the app for the first time.)*

---

## Dataset Description
- **Dataset:** UCI Default of Credit Card Clients (Dataset ID 350)
- **Geography & Period:** Taiwan credit card clients, April–September 2005 billing history predicting October 2005 default.
- **Dimensions:** 30,000 rows × 25 raw columns (1 ID + 23 original attributes + 1 binary target)
- **Target (`default_payment_next_month`):**
  - `0` (Non-Default): **23,364** borrowers (**77.88%**)
  - `1` (Default): **6,636** borrowers (**22.12%**)
  - Imbalance ratio: **3.521 : 1**
- **Source Note:** *Give Me Some Credit* (Kaggle) requires Kaggle API credentials, so this public UCI dataset was legitimately downloaded and documented as the fallback source.
- **Protected / Demographic Columns (`sex`, `education`, `marriage`, `age`):** Explicitly **excluded** from the predictive feature matrix and retained solely for post-training fairness auditing.

---

## Data Preprocessing & Feature Engineering
1. **Quality Audit & Cleaning (`ml/data_loader.py`):**
   - `0` missing values before and after cleaning; `SimpleImputer(strategy="median")` is still included inside pipelines for robustness against missing future inputs.
   - `345` undocumented `education` codes `{0, 5, 6}` mapped to `4` (*others*); `54` undocumented `marriage` codes `{0}` mapped to `3` (*others*). Raw backups preserved as `education_raw` and `marriage_raw`.
   - `35` duplicate feature+target rows with distinct customer IDs were documented and retained.
   - `1,930` rows with negative bill amounts (valid refunds/overpayments) and IQR outliers (genuine high-limit accounts) were retained.
2. **Stratified 3-Way Split (`ml/preprocessing.py`, `random_state=42`):**
   - **Train:** 19,200 rows (64%) — model fitting & 5-fold Stratified CV
   - **Validation:** 4,800 rows (16%) — model selection & threshold tuning
   - **Test:** 6,000 rows (20%) — untouched until final evaluation
3. **12 Row-Wise Engineered Features (`ml/feature_engineering.py`, zero leakage):**
   - Utilization: `utilization_latest`, `utilization_mean`, `utilization_max`
   - Safe payment-to-bill ratios: `payment_ratio_latest`, `payment_ratio_mean` (handles zero/credit bills without `NaN`/`inf`)
   - 6-month exposure & repayment: `total_bill_6m`, `total_paid_6m`, `bill_trend_6m`, `net_balance_change`
   - Delinquency severity & persistence: `max_delinquency`, `num_delayed_months`, `severe_delay_count`

---

## Machine Learning Methodology
- **Model 1 — Logistic Regression (Interpretable Baseline):** `FeatureEngineer → SimpleImputer → StandardScaler → LogisticRegression(class_weight="balanced", max_iter=1000)`. Tuned `C ∈ {0.05, 0.2, 1.0}` via 5-fold Stratified CV; selected **`C=0.2`** (mean CV ROC-AUC: `0.7689 ± 0.0082`).
- **Model 2 — Random Forest (Nonlinear Ensemble):** `FeatureEngineer → SimpleImputer → RandomForestClassifier(class_weight="balanced_subsample")`. Compared `depth=8, leaf=15, n_estimators=200` vs `depth=12, leaf=10, n_estimators=250` via 5-fold Stratified CV; selected **`max_depth=8, min_samples_leaf=15, n_estimators=200`** (mean CV ROC-AUC: `0.7862 ± 0.0074` vs `0.7837 ± 0.0079`).
- **Model Selection Rule:** Validation composite score combining ROC-AUC (`0.40`), PR-AUC (`0.35`), and F1 (`0.25`) — **never accuracy alone**.

---

## Model Comparison & Actual Results

### Validation Set Results (Used for Selection & Threshold Tuning — `n = 4,800`)
| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.50 (default) | 0.7467 | 0.4474 | 0.6168 | 0.5186 | 0.7521 | 0.5054 | 0.1885 |
| Logistic Regression | 0.61 (tuned F1) | 0.7994 | 0.5478 | 0.5339 | 0.5408 | 0.7521 | 0.5054 | 0.1885 |
| Random Forest | 0.50 (default) | 0.7629 | 0.4727 | 0.6196 | 0.5363 | 0.7818 | 0.5508 | 0.1750 |
| **Random Forest** ★ | **0.55 (tuned F1)** | **0.7854** | **0.5135** | **0.5744** | **0.5422** | **0.7818** | **0.5508** | **0.1750** |

### Untouched Final Test Set Results (Evaluated Once — `n = 6,000`)
| Model | Threshold | Accuracy | Precision | Recall (Default) | F1-Score | ROC-AUC | PR-AUC | Brier Score (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.50 (default) | 0.7445 | 0.4433 | 0.6074 | 0.5126 | 0.7570 | 0.5216 | 0.1883 |
| Logistic Regression | 0.61 (tuned F1) | 0.7855 | 0.5151 | 0.5154 | 0.5153 | 0.7570 | 0.5216 | 0.1883 |
| Random Forest | 0.50 (default) | 0.7600 | 0.4674 | 0.6104 | 0.5294 | 0.7791 | 0.5562 | 0.1755 |
| **Random Forest (Selected)** ★ | **0.55 (tuned F1)** | **0.7858** | **0.5142** | **0.5742** | **0.5425** | **0.7791** | **0.5562** | **0.1755** |

*Untouched Test Confusion Matrix — Random Forest (`t = 0.55`):* `TP = 762`, `FN = 565`, `FP = 720`, `TN = 3,953` (`FPR = 15.41%`, `FNR = 42.58%`).

*Validation-Derived Demonstration Risk Bands (NOT official banking standards):*
| Risk Band | Probability Range | Test Borrowers | Observed Actual Default Rate |
|---|---|---:|---:|
| Low Risk | `p < 0.40` | 3,638 (60.63%) | **10.75%** |
| Medium Risk | `0.40 ≤ p < 0.55` | 880 (14.67%) | **19.77%** |
| High Risk | `p ≥ 0.55` | 1,482 (24.70%) | **51.42%** |

### Why Accuracy Alone Misleads Here
At tuned thresholds, Logistic Regression (`78.55%`) and Random Forest (`78.58%`) differ by only **0.03%** in accuracy — yet Random Forest catches **78 more actual defaults** (762 vs. 684) and improves ROC-AUC (`+0.0221`), PR-AUC (`+0.0346`), and Brier calibration (`−0.0128`).

---

## SHAP Explainability
Global impact computed with `shap.TreeExplainer` over 250 test-set borrowers (`reports/feature_importance.json`):

| Rank | Feature | Mean `|SHAP Impact|` | Type |
|---:|---|---:|---|
| 1 | `max_delinquency` (Worst delay status, 6m) | `0.0439` | Engineered |
| 2 | `severe_delay_count` (Months delayed ≥ 2m) | `0.0423` | Engineered |
| 3 | `pay_0` (Sep repayment status) | `0.0390` | Raw |
| 4 | `num_delayed_months` (Months delayed ≥ 1m) | `0.0346` | Engineered |
| 5 | `pay_2` (Aug repayment status) | `0.0166` | Raw |

*Note: SHAP values capture statistical associations learned by the model — **not** causal effects.*

---

## Fairness Audit & Limitations
Demographic attributes (`sex`, `education`, `marriage`, `age`) were **excluded** from model inputs. Post-training auditing on the untouched test set at `t = 0.55` (`reports/fairness_audit.json`) highlights why exclusion alone does **not** eliminate disparities (proxy discrimination):
- **`sex`:** Male (code 1) Recall `56.68%` / FPR `16.89%`; Female (code 2) Recall `57.96%` / FPR `14.44%`.
- **`education`:** Graduate School FPR `11.71%` vs. High School FPR `18.59%`; `Others` (`n = 82`) Recall `20.00%` / FNR `80.00%`.
- **`marriage`:** Married Recall `56.74%`, Single Recall `58.58%`, `Others` (`n = 75`) Recall `33.33%` / FNR `66.67%`.
- **`age_group`:** Recall spanned `52.17%` (`60+`, `n = 76`) to `60.89%` (`<=29`, `n = 1,912`).

**Key Limitations:**
1. Historical **2005 single-market data** (Taiwan credit cards) — will not generalize directly to modern portfolios or other loan products.
2. Missing core underwriting signals: verified income, debt-to-income ratio, employment history, external bureau scores.
3. Balanced class weights shift predicted probabilities upward (Brier `0.1755`); real deployments should apply isotonic/Platt calibration and profit-based cost thresholds.
4. No claim of fairness, production readiness, or regulatory compliance.

---

## Visual Reports
Genuine Matplotlib/Seaborn figures generated directly from the real UCI dataset and test-set predictions are saved in `reports/figures/`:

| ROC Curve Comparison | Precision-Recall Curve |
| :---: | :---: |
| ![ROC Curve Comparison](reports/figures/roc_curve_comparison.png) | ![PR Curve Comparison](reports/figures/pr_curve_comparison.png) |

| Final Confusion Matrix | Top 12 Feature Importances |
| :---: | :---: |
| ![Confusion Matrix](reports/figures/confusion_matrix_final.png) | ![Feature Importance](reports/figures/feature_importance.png) |

| Target Distribution | Default Rate by Repayment Status |
| :---: | :---: |
| ![Target Distribution](reports/figures/target_distribution.png) | ![Default Rate by pay_0](reports/figures/default_rate_by_pay0.png) |

*(Additional figures in `reports/figures/`: `correlation_heatmap.png` and `credit_limit_distribution.png`. Live Streamlit browser screenshots were not captured automatically because Chrome remote debugging was unavailable in the build environment; no synthetic UI screenshots were added.)*

---

## Installation & Quick Start

```bash
git clone https://github.com/Gnanesh2864/CreditGuard-Credit-Risk-Prediction.git
cd CreditGuard-Credit-Risk-Prediction
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On first launch, the dashboard loads the pre-trained models from `models/` immediately, initializes a local SQLite database at `database/creditguard.db`, and downloads/prepares the UCI dataset automatically if `data/processed/credit_default_clean.csv` is not yet present.

**Or use the included lifecycle scripts (macOS / Linux):**
```bash
chmod +x setup.sh start.sh stop.sh
./setup.sh    # creates .venv, installs pinned deps, downloads dataset, verifies models
./start.sh    # runs Streamlit in the background at http://localhost:8501
./stop.sh     # stops Streamlit cleanly
```

**To reproduce model training from scratch:**
```bash
python scripts/download_dataset.py
python -m ml.train
```

---

## Running Tests
```bash
pytest -v
```
Tests cover dataset loading & cleaning, zero/negative bill feature engineering, stratified split demographic isolation, preprocessing pipelines, model reproducibility, probability validity, SHAP/local explanations, batch CSV invalid-row flagging, SQLite parameterized CRUD operations, and syntax compilation of all 7 Streamlit pages.

---

## Documentation & Interview Preparation
All 10 companion learning and interview guides are preserved inside [`INTERVIEW_PREPARATION/`](INTERVIEW_PREPARATION/):
- `PROJECT_EXPLANATION.md` — Simple end-to-end overview & ECL framing
- `DATASET_EXPLANATION.md` — Feature dictionary & cleaning decisions
- `ML_CONCEPTS.md` — Logistic Regression, Random Forest, scaling, imbalance & CV
- `METRICS_EXPLANATION.md` — Confusion matrix math with actual CreditGuard numbers
- `CODE_WALKTHROUGH.md` — File-by-file architecture trace
- `INTERVIEW_QUESTIONS.md` — 65 Q&As across 10 categories
- `PROJECT_PITCH.md` — 30-second, 2-minute, and 5-minute spoken pitches
- `LEARNING_ROADMAP.md` — Sequential self-study plan
- `MOCK_INTERVIEW.md` — Realistic banking/FinTech interview transcript
- `RESUME_BULLETS.md` — Strictly factual resume bullet variants

---

## Dataset Attribution & License
- **Dataset:** Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480.
- **Source:** [UCI Machine Learning Repository — Dataset 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- **License:** CC BY 4.0

---

## Disclaimer
This software is provided solely for educational and portfolio demonstration purposes. Predictions are statistical estimates derived from historical public data and must **not** be used for real-world lending, credit scoring, or financial decision-making.
