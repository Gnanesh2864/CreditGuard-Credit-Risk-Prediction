# CreditGuard — Project Explanation (Simple English Guide)

## 1. What Problem Are We Solving?
When a bank or financial institution lends money (through credit cards, personal loans, or lines of credit), some borrowers may fail to make their required repayments on time. This failure is called **loan default**.

If a lender cannot estimate default risk well, two costly mistakes happen:
- **Missed defaults (False Negatives):** Lending to a borrower who later defaults causes direct financial losses.
- **Unnecessary rejections (False Positives):** Turning away a creditworthy borrower loses revenue and can unfairly deny access to credit.

**CreditGuard** solves this problem as an **educational decision-support system**: given a borrower's recent 6-month credit repayment, billing, and payment history, it estimates the statistical probability of default next month, groups the risk into Low / Medium / High bands, and explains which financial factors drove that estimate.

## 2. Why Is Credit Risk Important?
Credit risk is one of the largest risks on a bank's balance sheet. Banks estimate three classic components for expected credit loss:
$$EL = PD \times LGD \times EAD$$
- **PD (Probability of Default):** How likely is the borrower to default? *(This is what CreditGuard predicts!)*
- **LGD (Loss Given Default):** What fraction of the balance is lost if default happens?
- **EAD (Exposure at Default):** How much money is owed at the moment of default?

CreditGuard focuses specifically on **PD modeling** using supervised machine learning.

## 3. What Is the Exact Objective?
1. Load, clean, and analyze a real public credit dataset (**UCI Default of Credit Card Clients**, 30,000 accounts).
2. Engineer financially meaningful features strictly row-wise (zero data leakage).
3. Train and compare **two understandable models**: Logistic Regression (linear baseline) and Random Forest (nonlinear ensemble).
4. Evaluate rigorously on an untouched 6,000-row test set using imbalance-aware metrics (ROC-AUC, PR-AUC, Recall, F1, Brier Score).
5. Explain predictions with **SHAP** and feature importance (clearly distinguishing association from causation).
6. Deliver an interactive **Streamlit** dashboard with individual assessment, batch CSV scoring, SQLite prediction history, and a demographic fairness audit.

## 4. How the System Works (End-to-End Flow)
```mermaid
flowchart LR
    A["UCI Raw Dataset (.xls)\n30,000 Borrowers"] --> B["Cleaning & Validation\n(ml/data_loader.py)"]
    B --> C["Stratified Split\n64% Train / 16% Val / 20% Test"]
    C --> D["Feature Engineering\n19 Raw -> 31 Features\n(ml/feature_engineering.py)"]
    D --> E["Model Training\nLogistic Regression & Random Forest\n(ml/train.py)"]
    E --> F["Evaluation, SHAP & Fairness Audit\n(ml/evaluate.py, ml/explain.py)"]
    F --> G["Saved Models & Reports\n(models/, reports/)"]
    G --> H["Streamlit Dashboard\n(app.py + 7 pages/)"]
    H --> I["SQLite Prediction History\n(database/db.py)"]
```

## 5. Main Modules
| Module | Responsibility |
|---|---|
| `ml/config.py` | Central paths, feature lists, labels, descriptions, seed (`42`), split ratios. |
| `ml/data_loader.py` | Downloads/loads UCI Excel dataset, cleans undocumented codes, checks duplicates/outliers, outputs `credit_default_clean.csv` and `data_quality_report.json`. |
| `ml/feature_engineering.py` | Creates 12 row-wise financial ratios/indicators (utilization, payment ratios, delinquency counts, 6-month trend). |
| `ml/preprocessing.py` | Stratified 64/16/20 split keeping demographics isolated; Scikit-learn pipelines prevent leakage. |
| `ml/train.py` | 5-fold Stratified CV tuning, validation model selection, threshold derivation, single untouched test evaluation, chart/JSON export. |
| `ml/evaluate.py` | Classification metrics, ROC/PR/Calibration curves, risk threshold selection, demographic fairness audit. |
| `ml/explain.py` | Global importance (Gini & standardized coefficients) + SHAP TreeExplainer local explanations. |
| `ml/predict.py` | Input validation, single-borrower prediction, batch CSV scoring without silently dropping invalid rows. |
| `database/db.py` | Safe parameterized SQLite CRUD layer storing non-PII assessment history. |
| `app.py` + `pages/` | Clean 7-page Streamlit FinTech interface. |
