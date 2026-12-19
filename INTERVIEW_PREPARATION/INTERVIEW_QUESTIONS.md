# CreditGuard — 65 Interview Questions & Answers

Organized across 10 core interview categories. Every answer reflects the **actual implemented code and verified experimental results** of CreditGuard.

---

## 1. Basic Project Questions (Q1–Q7)

**Q1. What is CreditGuard?**  
CreditGuard is an educational credit risk assessment and loan default prediction platform built with Python 3.12, Pandas, NumPy, Scikit-learn, Plotly, SHAP, SQLite, and Streamlit. It estimates next-month default probabilities from borrower financial history and explains the predictions transparently.

**Q2. Who is the intended user?**  
Students, analysts, and learners exploring how predictive credit scoring works. It is explicitly an educational decision-support tool, **not** an automated bank lending engine.

**Q3. What are the main features of the application?**  
A 7-page Streamlit dashboard: Overview Dashboard, Individual Credit Risk Assessment (with presets and SHAP explanations), Model Performance (with ROC/PR/Calibration curves & fairness audit), Explainable AI explorer, Batch CSV Prediction (with validation reporting), SQLite Prediction History, and About/Methodology.

**Q4. Why did you choose Streamlit instead of React + FastAPI?**  
To keep the architecture simple, maintainable, and easy to explain end-to-end during interviews while still delivering interactive Plotly charts, validated forms, CSV uploads, and SQLite persistence.

**Q5. How does the app prevent users from treating predictions as loan approvals?**  
Every primary page displays an educational disclaimer banner, labels outputs as statistical probability estimates (`Low / Medium / High Risk`), avoids "Approved / Rejected" labels, and discloses dataset limitations.

**Q6. Does CreditGuard require a GPU, cloud account, or paid API?**  
No. Everything runs locally on CPU (macOS Apple Silicon compatible) with free open-source libraries and a local SQLite database.

**Q7. How can someone run the project locally?**  
Run `./setup.sh` to create `.venv`, install `requirements.txt`, download/clean the dataset, initialize SQLite, and train the models; then run `./start.sh` to open `http://localhost:8501`.

---

## 2. Banking and Financial Concepts (Q8–Q14)

**Q8. What is credit risk?**  
The risk that a borrower fails to repay a debt or meet contractual credit obligations on time, causing financial loss to the lender.

**Q9. What is Expected Credit Loss (ECL)?**  
$EL = PD \times LGD \times EAD$, where PD is Probability of Default, LGD is Loss Given Default (fraction lost if default occurs), and EAD is Exposure at Default (outstanding balance). CreditGuard estimates **PD**.

**Q10. What is credit utilization ratio?**  
The proportion of a borrower's credit limit currently used (`bill_amt / limit_bal`). High sustained utilization often signals financial stress or liquidity pressure.

**Q11. Why are delinquency codes (`pay_0`–`pay_6`) so predictive in banking?**  
Recent repayment behavior is one of the strongest indicators of near-term cash-flow strain. In our data, borrowers delayed 2+ months show dramatically higher next-month default rates than borrowers paying duly.

**Q12. What is revolving credit (`pay_0 = 0`) vs paying duly (`pay_0 = -1`)?**  
Paying duly (`-1`) means paying the full statement balance on time. Revolving (`0`) means carrying a balance forward while paying at least the minimum required amount.

**Q13. Why do negative bill statements appear in credit card datasets?**  
Refunds, merchant credits, chargebacks, or customer overpayments create negative balances (we found 1,930 rows with at least one negative monthly bill statement). They are valid banking events, not errors.

**Q14. What is the difference between a risk model and credit underwriting?**  
A risk model produces a statistical probability from historical data. Actual underwriting combines bureau scores, verified income, debt-to-income ratios, collateral, legal/regulatory compliance, macroeconomic policy, and human review.

---

## 3. Dataset Questions (Q15–Q21)

**Q15. Which dataset did you use and why?**  
The **UCI Default of Credit Card Clients** dataset (ID 350, Yeh & Lien 2009, CC BY 4.0). The primary dataset (*Give Me Some Credit*, Kaggle) requires Kaggle API credentials, which were unavailable in this environment, so UCI was used as the documented public fallback.

**Q16. How large is the dataset?**  
30,000 borrower rows and 25 raw columns (1 ID, 23 original features, 1 binary target).

**Q17. What is the exact target definition?**  
`default_payment_next_month`: `1` if the cardholder defaulted in October 2005 (following the April–September 2005 history), and `0` otherwise.

**Q18. How imbalanced is the dataset?**  
23,364 non-defaults (**77.88%**) vs 6,636 defaults (**22.12%**), an imbalance ratio of **3.521 : 1**.

**Q19. Were there any missing values?**  
Zero missing (`NaN`) cells before and after cleaning. Still, our Scikit-learn pipeline includes `SimpleImputer(strategy="median")` so missing numeric values encountered in future batch/API inputs are handled safely.

**Q20. Did you find any anomalous categorical values?**  
Yes. `education` had 345 rows with undocumented codes `{0, 5, 6}`, mapped to `4` (others). `marriage` had 54 rows with undocumented code `{0}`, mapped to `3` (others). Original raw codes were preserved as `education_raw` and `marriage_raw`.

**Q21. Why did you keep the 35 duplicate feature+target rows?**  
Because every row had a unique customer `ID`. In real portfolios, distinct inactive customers can legitimately have identical zero-balance profiles. We documented them transparently instead of deleting real customers.

---

## 4. Data Preprocessing & Feature Engineering Questions (Q22–Q28)

**Q22. How did you split the dataset?**  
A stratified two-step split (`random_state=42`): **64% Train (19,200)**, **16% Validation (4,800)**, and **20% Test (6,000)** — preserving the exact 22.12% default rate across all three splits.

**Q23. Why use a three-way split instead of just train/test?**  
So the **test set stays 100% untouched** during model selection and probability threshold tuning. Using the test set to pick thresholds would leak information and produce overly optimistic metrics.

**Q24. How did you prevent data leakage?**  
1) Locked away the test set first. 2) Computed all 12 engineered features strictly row-wise. 3) Put `FeatureEngineerTransformer`, `SimpleImputer`, and `StandardScaler` inside Scikit-learn `Pipeline` objects fit only on training folds during 5-fold CV.

**Q25. Why exclude `sex`, `education`, `marriage`, and `age` from modeling?**  
To avoid directly using sensitive demographic attributes as predictive inputs. We isolated them into separate `audit_*` DataFrames strictly for post-training fairness auditing.

**Q26. What engineered features did you create?**  
12 financial features: `utilization_latest`, `utilization_mean`, `utilization_max`, `payment_ratio_latest`, `payment_ratio_mean`, `total_bill_6m`, `total_paid_6m`, `bill_trend_6m`, `net_balance_change`, `max_delinquency`, `num_delayed_months`, and `severe_delay_count`.

**Q27. How do you handle division by zero in `payment_ratio_latest`?**  
When `bill_amt1 > 1.0`, we divide `pay_amt1 / bill_amt1` and clip to `[0.0, 5.0]`. When `bill_amt1 <= 1.0` (zero or credit bill), we return `1.0` if the borrower made a positive payment, else `0.0`. No `NaN` or `inf` ever escapes.

**Q28. Why did you NOT delete IQR outliers in `limit_bal` or `bill_amt1`?**  
In banking data, high credit limits and large bill statements belong to real affluent or high-spending clients, not sensor errors. Deleting them would bias the model away from real portfolio segments.

---

## 5. Machine Learning Questions (Q29–Q36)

**Q29. Why use Logistic Regression as the baseline?**  
It is simple, fast, well-grounded mathematically, outputs direct probabilities via the sigmoid function, and yields interpretable log-odds coefficients to benchmark nonlinear models against.

**Q30. What does L2 regularization (`C`) do in Logistic Regression?**  
It penalizes large squared weights ($\lambda \sum w_i^2$), reducing overfitting especially when features like `bill_amt1`–`bill_amt6` are correlated. Smaller `C` means stronger regularization. We tuned `C` over `[0.05, 0.2, 1.0]` and selected `C=0.2`.

**Q31. Why scale features for Logistic Regression but not for Random Forest?**  
Logistic Regression optimizes weighted linear combinations with L2 penalty, so large-scale NT$ features would distort regularization without `StandardScaler`. Decision trees split on feature rank orderings, which are invariant to monotonic scaling.

**Q32. How does Random Forest reduce overfitting compared to a single decision tree?**  
It combines **200 trees** trained on bootstrap samples with random feature subsets at each split and averages their probability predictions, sharply reducing variance.

**Q33. What Random Forest hyperparameters were chosen and why?**  
`n_estimators=200`, `max_depth=8`, `min_samples_leaf=15`, `class_weight="balanced_subsample"`. In 5-fold CV, `max_depth=8` scored **0.7862** ROC-AUC vs **0.7837** for `max_depth=12` — deeper trees began overfitting noise.

**Q34. How did you handle class imbalance during training?**  
By using `class_weight="balanced"` in Logistic Regression and `class_weight="balanced_subsample"` in Random Forest (up-weighting default errors during training without resampling validation or test data), plus tuning classification thresholds on the validation set.

**Q35. Why didn't you apply SMOTE before splitting the dataset?**  
Applying SMOTE before splitting leaks synthetic copies of training borrowers into the test set, artificially inflating recall and ROC-AUC.

**Q36. Why only two models (Logistic Regression and Random Forest)?**  
To maintain a clean, transparent linear-vs-nonlinear comparison where every algorithm, hyperparameter, and evaluation tradeoff can be understood and defended deeply without unnecessary complexity.

---

## 6. Model Comparison & Selection Questions (Q37–Q42)

**Q37. Compare the final untouched test-set performance of both models.**  
At validation-tuned thresholds:  
- **Logistic Regression (`t=0.61`):** Acc `0.7855`, Prec `0.5151`, Rec `0.5154`, F1 `0.5153`, ROC-AUC `0.7570`, PR-AUC `0.5216`, Brier `0.1883`.  
- **Random Forest (`t=0.55`):** Acc `0.7858`, Prec `0.5142`, Rec `0.5742`, F1 `0.5425`, ROC-AUC `0.7791`, PR-AUC `0.5562`, Brier `0.1755`.

**Q38. Why was Random Forest selected?**  
It beat Logistic Regression on validation and test ROC-AUC (+0.0221 test), PR-AUC (+0.0346 test), F1 (+0.0272 test), default Recall (+5.88 pp — catching 762 vs 684 defaults), and Brier calibration (−0.0128).

**Q39. Why was Accuracy nearly identical between the two models?**  
Because 77.88% of borrowers are non-defaults. Random Forest captured 78 more real defaults at the cost of 76 extra false positives, shifting recall dramatically while leaving net accuracy almost unchanged (78.58% vs 78.55%).

**Q40. How well do the risk bands separate real test defaults?**  
Monotonically across all 6,000 test borrowers:  
- Low Risk (`p < 0.40`): 3,638 borrowers → **10.75%** observed default rate.  
- Medium Risk (`0.40 ≤ p < 0.55`): 880 borrowers → **19.77%** observed default rate.  
- High Risk (`p ≥ 0.55`): 1,482 borrowers → **51.42%** observed default rate.

**Q41. Are the Low/Medium/High thresholds official banking standards?**  
No. They are transparent educational demonstration thresholds derived from the validation set (`0.55` maximizes validation F1; `0.40` separates lower-risk borrowers).

**Q42. When might a bank still prefer Logistic Regression over Random Forest?**  
When strict regulatory governance, simplicity, monotonic scorecards, or fast auditable credit-reason codes outweigh a ~0.02 ROC-AUC improvement.

---

## 7. Evaluation Metrics Questions (Q43–Q49)

**Q43. Why is Accuracy alone insufficient for credit default prediction?**  
A model predicting "Non-Default" for everyone achieves **77.88%** accuracy while catching **0%** of defaults.

**Q44. Explain Precision vs Recall in lending terms.**  
- **Recall (57.42%):** Of all real defaulters, what fraction did we flag? Missing defaults (low recall) causes credit losses.  
- **Precision (51.42%):** Of everyone we flagged High Risk, what fraction actually defaulted? False alarms (low precision) reject good customers.

**Q45. What does ROC-AUC = 0.7791 mean intuitively?**  
If we randomly pick one defaulter and one non-defaulter from the test set, Random Forest assigns a higher default probability to the defaulter **77.91%** of the time.

**Q46. Why report PR-AUC alongside ROC-AUC?**  
Because ROC-AUC uses False Positive Rate (`FP / (FP+TN)`), which stays small when there are many true negatives. PR-AUC focuses directly on the minority default class (`0.5562` vs baseline `0.2212`).

**Q47. What is the Brier Score?**  
Mean squared difference between predicted probability $p_i$ and actual outcome $y_i \in \{0,1\}$. Lower is better. Random Forest improved Brier Score from `0.1883` to `0.1755`.

**Q48. What happens if you lower the classification threshold from 0.55 to 0.40?**  
Recall increases (fewer missed defaults / lower FNR), while Precision drops (more false positives / higher FPR). At `0.50` default, Random Forest Recall was `61.04%` vs `57.42%` at `0.55`.

**Q49. Read off the Random Forest test confusion matrix at `t=0.55`.**  
`TP = 762` (caught defaults), `FN = 565` (missed defaults), `FP = 720` (false alarms), `TN = 3,953` (correct non-defaults); total = `6,000`.

---

## 8. Explainable AI & Fairness Questions (Q50–Q55)

**Q50. What are the top features according to SHAP TreeExplainer?**  
On 250 test borrowers: 1) `max_delinquency` (0.0439), 2) `severe_delay_count` (0.0423), 3) `pay_0` (0.0390), 4) `num_delayed_months` (0.0346), 5) `pay_2` (0.0166). Three of the top four are engineered features!

**Q51. Difference between Gini importance and SHAP?**  
Gini importance measures total average impurity reduction across splits (global only, can slightly favor high-cardinality numeric features). SHAP computes exact game-theoretic positive/negative contributions for **individual predictions** as well as global impact.

**Q52. Are SHAP values causal explanations?**  
**No.** They explain *statistical associations* learned by the model — not that changing one field causes default in real life.

**Q53. What did your demographic fairness audit find?**  
At threshold `0.55` on the test set:  
- `sex`: Recall `56.68%` (code 1) vs `57.96%` (code 2); FPR `16.89%` vs `14.44%`.  
- `education`: FPR `11.71%` (Graduate School) vs `18.59%` (High School). `Others` (`n=82`) showed `20.0%` recall (`80.0%` FNR).  
- `marriage`: `Others` (`n=75`) showed `33.33%` recall (`66.67%` FNR).

**Q54. If demographic columns were excluded, why do group gaps still exist?**  
Because financial features (like credit limit or past utilization) correlate with socioeconomic and demographic patterns — a phenomenon called **proxy discrimination**.

**Q55. Why did you flag small sample sizes (`< 50`) in the audit?**  
With few samples (or few positive defaults), metrics like recall and FNR swing wildly due to random variance and should not be over-interpreted.

---

## 9. Python & Implementation Questions (Q56–Q60)

**Q56. How does your app guarantee training and inference preprocessing match exactly?**  
Both `ml/train.py` and `ml/predict.py` invoke the exact same pickled `sklearn.pipeline.Pipeline` containing `FeatureEngineerTransformer` and `SimpleImputer` (plus `StandardScaler` for Logistic Regression).

**Q57. How do you prevent SQL injection in `database/db.py`?**  
Every query uses `?` parameterized bindings (`sqlite3`) and sorting columns are checked against a strict Python `allowed_sort_cols` dictionary allow-list.

**Q58. How does Batch Prediction handle invalid rows?**  
It checks every row against numeric finiteness and range bounds, scores valid rows, and explicitly returns `invalid_records` with 1-based row numbers and failure reasons plus a downloadable error CSV — never silently dropping rows.

**Q59. Why use `@st.cache_resource` for the model and `@st.cache_data` for the dataset?**  
`@st.cache_resource` keeps the trained model object in memory across reruns without copying/serializing it. `@st.cache_data` caches serializable DataFrames and JSON reports cleanly.

**Q60. What do your Pytest tests cover?**  
16 automated tests covering dataset loading/cleaning, feature engineering zero-bill edge cases, stratified split isolation (no demographic leakage), preprocessing shapes, model reproducibility, probability validity, SHAP/local explanations, batch invalid-row flagging, SQLite CRUD, and syntax compilation of all 7 pages.

---

## 10. Challenging Follow-Up Questions (Q61–Q65)

**Q61. Is `0.7791` ROC-AUC good enough for a real bank?**  
It is solid for a public 2005 dataset missing income, employment, and bureau scores (published benchmarks on UCI typically fall around `0.75–0.78`), but a real bank would evaluate economic value, richer bureau data, calibration, stability across economic cycles, and regulatory approval before deploying.

**Q62. If you added income and debt-to-income ratio, how would your pipeline change?**  
I would add them to `RAW_FINANCIAL_FEATURES`, validate non-negative bounds in `ml/predict.py`, engineer DTI ratios safely, retrain both models on a new split, and re-run calibration and fairness audits.

**Q63. Notice `class_weight="balanced"` pushes predicted probabilities upward! What does that imply?**  
Great catch! Balanced class weights distort raw posterior probabilities toward 0.50 (which is why our Brier score is ~0.1755 and our tuned F1 threshold is 0.55 rather than 0.22). In production, applying Platt scaling or isotonic calibration on a held-out calibration set would align predicted probabilities with true default frequencies.

**Q64. How would you monitor CreditGuard after deployment?**  
Track data drift (Population Stability Index — PSI on `pay_0`, `limit_bal`, `utilization_latest`), prediction-score drift, and delayed target performance (realized default rate, ROC-AUC, calibration) once next-month outcomes arrive.

**Q65. What would happen in a recession?**  
Historical relationships shift (concept drift): borrowers who looked "Low Risk" in a stable period can default at much higher rates during macroeconomic shocks. Static models trained on one 2005 snapshot must be stress-tested and periodically retrained.
