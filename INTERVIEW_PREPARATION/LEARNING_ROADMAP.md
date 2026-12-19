# CreditGuard — Sequential Learning Roadmap

Follow this order to master and defend every part of CreditGuard.

| Step | Topic | Why It Matters | Project File | What You Should Be Able to Explain | Small Practical Exercise |
|---|---|---|---|---|---|
| 1 | Credit Risk Basics (`PD`, `LGD`, `EAD`) | Grounding in banking terminology shows domain awareness. | `INTERVIEW_PREPARATION/PROJECT_EXPLANATION.md` | Difference between PD, LGD, EAD and cost of FN vs FP. | Write out a 2-line expected loss example for a NT$100,000 loan. |
| 2 | Dataset Inspection & Data Quality | Real datasets contain undocumented codes & quirks. | `ml/data_loader.py`, `notebooks/credit_risk_eda.ipynb` | Target definition, 22.12% imbalance, education/marriage code fixes, negative bills. | Open `credit_risk_eda.ipynb` and check default rate for `pay_0 >= 2`. |
| 3 | Feature Engineering & Leakage Prevention | Poor feature pipelines invalidate ML results. | `ml/feature_engineering.py`, `ml/preprocessing.py` | Why ratios help, safe zero-bill handling, why row-wise ops avoid leakage. | Trace `payment_ratio_latest` when `bill_amt1 = -500` and `pay_amt1 = 200`. |
| 4 | Logistic Regression & Scaling | Core interpretable banking baseline. | `ml/preprocessing.py`, `ml/train.py` | Sigmoid formula, log-odds, L2 regularization `C`, why scaling is required. | Compare top 5 positive vs negative coefficients in `reports/feature_importance.json`. |
| 5 | Random Forest & Variance Control | Classic nonlinear ensemble benchmark. | `ml/train.py` | Bootstrap sampling, random feature subsets, why `max_depth=8` beat `12`. | Check 5-fold CV AUC diff between `depth=8` and `depth=12` in `model_comparison.json`. |
| 6 | Imbalance-Aware Metrics & Thresholding | Accuracy misleads on imbalanced portfolios. | `ml/evaluate.py`, `pages/model_performance.py` | ROC-AUC, PR-AUC, Recall, Precision, F1, Brier Score, threshold tradeoff. | Move the sliders on **Credit Risk Assessment** and observe category changes. |
| 7 | Explainable AI (SHAP) | Banks require transparent model reasoning. | `ml/explain.py`, `pages/explainable_ai.py` | Global vs local SHAP, TreeExplainer, why association ≠ causation. | Compare row #13's SHAP explanation against a Low-Risk example profile. |
| 8 | Fairness Auditing & Responsible AI | Removing demographics does not guarantee fairness. | `ml/evaluate.py`, `reports/fairness_audit.json` | Proxy discrimination, group FPR/FNR gaps, small-sample warnings. | Inspect `education` FPR gap between Graduate School (11.7%) and High School (18.6%). |
| 9 | Safe Inference, SQLite & Testing | Demonstrates solid software engineering habits. | `ml/predict.py`, `database/db.py`, `tests/` | Input bounds, parameterized SQL (no injection), not dropping bad CSV rows. | Run `.venv/bin/pytest -v` and break 1 row in the sample CSV to test Batch Prediction. |
