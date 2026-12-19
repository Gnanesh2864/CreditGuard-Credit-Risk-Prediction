# CreditGuard — Realistic Mock Interview Transcript

**Role:** Junior Data Scientist / Risk Analytics Analyst (Banking / FinTech)  
**Setting:** Technical + Domain Round

---

**Interviewer:** Tell me about CreditGuard in about a minute.  
**Candidate:** CreditGuard is an educational credit risk decision-support system built with Python, Scikit-learn, SHAP, SQLite, and Streamlit. I used the UCI Default of Credit Card Clients dataset of 30,000 borrowers, where 22.12% defaulted the following month. I engineered 12 row-wise financial features, kept demographic columns out of the model inputs, and compared Logistic Regression against Random Forest using a leakage-free 64/16/20 stratified split. Random Forest performed best across validation and untouched test metrics — achieving 0.7791 ROC-AUC, 0.5562 PR-AUC, and 57.4% default recall — and the dashboard provides SHAP local explanations, batch CSV validation, SQLite history, and a demographic fairness audit.

**Interviewer:** Why did you use the UCI dataset instead of Give Me Some Credit?  
**Candidate:** Give Me Some Credit is hosted on Kaggle and requires API credentials, which weren't configured in my environment. Rather than inventing fake data or getting blocked, I used the UCI Default of Credit Card Clients dataset as a legitimate, documented CC BY 4.0 fallback — and transparently disclosed that substitution in the README and dashboard.

**Interviewer:** Wait — both models got about 78.6% accuracy on your test set. Why bother with Random Forest?  
**Candidate:** That's actually the best proof of why accuracy alone is dangerous on imbalanced credit portfolios. A dummy model predicting "no default" for everyone gets 77.88% accuracy while missing 100% of defaults. At validation-tuned thresholds, Logistic Regression caught 684 of 1,327 defaults (51.5% recall), whereas Random Forest caught 762 defaults (57.4% recall) — 78 more caught defaults — while also improving ROC-AUC from 0.7570 to 0.7791, PR-AUC from 0.5216 to 0.5562, and Brier calibration from 0.1883 to 0.1755.

**Interviewer:** Hold on. If you work at a real bank, Random Forest is less interpretable than Logistic Regression. Would you definitely deploy Random Forest?  
**Candidate:** Not automatically. In regulated banking, model governance and explainability requirements might favor Logistic Regression (or a monotonic scorecard / constrained GAM) if the gain in ROC-AUC wasn't large enough to justify added complexity. In CreditGuard, I used SHAP TreeExplainer to make Random Forest's decisions inspectable, kept Logistic Regression saved as a benchmark, and noted that real bank selection depends on expected-loss impact, governance policy, and interpretability rules — not just AUC.

**Interviewer:** How did you prevent data leakage?  
**Candidate:** Three ways. First, I isolated the 20% test set (6,000 rows) immediately and never touched it during hyperparameter tuning, model comparison, or threshold selection. Second, all 12 engineered features are computed strictly row-wise — no global means or target encodings. Third, median imputation and `StandardScaler` live inside Scikit-learn `Pipeline` objects, so during 5-fold CV they are fit exclusively on each training fold.

**Interviewer:** You dropped `sex`, `education`, `marriage`, and `age` from the model. So is your model fair now?  
**Candidate:** No — dropping sensitive attributes does not guarantee fairness. Financial variables like credit limit or repayment history can correlate with demographics and act as proxies. In fact, when I ran my fairness audit on the test set at threshold 0.55, the false-positive rate was 11.7% for Graduate School vs 18.6% for High School, and 16.9% for Male (code 1) vs 14.4% for Female (code 2). Those gaps show why post-training auditing matters and why I never claim the model is unbiased.

**Interviewer:** What is the biggest weakness of this project?  
**Candidate:** Data recency and missing underwriting features. The UCI dataset is from Taiwanese credit card accounts in 2005 and lacks income, debt-to-income ratio, employment stability, and external credit bureau inquiries. Because of that, it cannot predict modern multi-product loan defaults, and its probability cutoffs are educational demonstrations — not bank underwriting standards. Also, in production I'd add probability calibration (isotonic/Platt scaling) and drift monitoring like PSI.
