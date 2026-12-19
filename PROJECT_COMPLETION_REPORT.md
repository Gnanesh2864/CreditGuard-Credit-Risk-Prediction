# CreditGuard — Project Completion Report

**Generated:** 2026-12-19  
**Project Directory:** `CreditGuard/` (repository root)  
**ZIP Archive:** Created locally outside Git (excluded via `.gitignore`)

---

## 1. Execution Environment
- **OS / Architecture:** macOS 27.3.0 (arm64 / Apple Silicon)
- **Python Used:** Python 3.12.4 (isolated `.venv/`)
- **GPU Required:** No (100% CPU local execution)
- **Docker Required:** No (per updated Streamlit + SQLite specification)

---

## 2. Dataset Actually Used
- **Name:** UCI Default of Credit Card Clients (Dataset ID 350, CC BY 4.0)
- **Source:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- **Citation:** Yeh, I. C., & Lien, C. H. (2009), *Expert Systems with Applications*, 36(2), 2473–2480.
- **Fallback Reason:** Primary dataset *Give Me Some Credit* (Kaggle) requires Kaggle API credentials (`~/.kaggle/kaggle.json` or `KAGGLE_*` env vars), which were not configured in this environment. Per instructions, the documented public UCI dataset was legitimately downloaded and used.
- **Shape:** 30,000 rows × 25 raw columns (27 cleaned columns including `education_raw` and `marriage_raw` audit backups)
- **Missing Values:** 0 before / 0 after cleaning
- **Target Distribution:** 23,364 non-defaults (77.88%) vs 6,636 defaults (22.12%); imbalance ratio **3.521 : 1**
- **Data Cleaning Highlights:**
  - Mapped 345 undocumented `education` codes `{0, 5, 6}` → `4` (others)
  - Mapped 54 undocumented `marriage` codes `{0}` → `3` (others)
  - Documented 35 duplicate feature+target rows (unique IDs — kept)
  - Retained 1,930 rows with negative bill statements (legitimate credits/overpayments)
  - Retained IQR outliers (real high-limit/high-bill clients)
  - Excluded sensitive demographic columns (`sex`, `education`, `marriage`, `age`) from model inputs; reserved strictly for post-training fairness auditing

---

## 3. Models Trained & Actual Test-Set Metrics
Stratified split (`random_state=42`): **19,200 train (64%) / 4,800 validation (16%) / 6,000 untouched test (20%)**.

### 5-Fold Stratified Cross-Validation (Training Set Only)
- Logistic Regression: `C=0.05` → 0.7688 (±0.0082), **`C=0.2` → 0.7689 (±0.0082)**, `C=1.0` → 0.7689 (±0.0081)
- Random Forest: **`max_depth=8, min_samples_leaf=15` → 0.7862 (±0.0074)**, `max_depth=12, min_samples_leaf=10` → 0.7837 (±0.0079)

### Untouched Test Set Metrics (Validation-Tuned F1 Thresholds)
| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.61 | 0.7855 | 0.5151 | 0.5154 | 0.5153 | 0.7570 | 0.5216 | 0.1883 |
| **Random Forest (Selected)** | **0.55** | **0.7858** | **0.5142** | **0.5742** | **0.5425** | **0.7791** | **0.5562** | **0.1755** |

*Untouched Test Confusion Matrix — Random Forest (`t=0.55`):* `TN=3,953 | FP=720 | FN=565 | TP=762` (FPR=0.1541, FNR=0.4258).

*Selected Model & Rationale:* **Random Forest** was selected over Logistic Regression based on validation and test ROC-AUC (+0.0221 test), PR-AUC (+0.0346 test), F1 (+0.0272 test), default Recall (+5.88 percentage points — catching 78 more actual defaults), and lower Brier score (−0.0128), rather than raw accuracy alone (which differed by only 0.03%).

*Validation-Derived Demonstration Risk Thresholds:*
- Low Risk (`p < 0.40`): 3,638 test borrowers (**10.75%** observed default rate)
- Medium Risk (`0.40 ≤ p < 0.55`): 880 test borrowers (**19.77%** observed default rate)
- High Risk (`p ≥ 0.55`): 1,482 test borrowers (**51.42%** observed default rate)

---

## 4. Explainability & Fairness Audit Results
- **Method:** SHAP `TreeExplainer` on 250 test samples (plus Gini importance and Logistic Regression standardized coefficients).
- **Top 5 SHAP Features:** `max_delinquency` (0.0439), `severe_delay_count` (0.0423), `pay_0` (0.0390), `num_delayed_months` (0.0346), `pay_2` (0.0166).
- **Fairness Audit (`t=0.55`, excluded demographic attributes):**
  - `sex`: Male (code 1) Recall 0.5668 / FPR 0.1689; Female (code 2) Recall 0.5796 / FPR 0.1444.
  - `education`: Graduate School FPR 0.1171 vs High School FPR 0.1859; `Others` (`n=82`) Recall 0.2000 / FNR 0.8000.
  - `marriage`: Married Recall 0.5674 / Single Recall 0.5858; `Others` (`n=75`) Recall 0.3333 / FNR 0.6667.
  - `age_group`: Recall ranged from 0.5217 (`60+`, `n=76`) to 0.6089 (`<=29`, `n=1,912`).

---

## 5. Automated Testing & Application Verification Status
- **Pytest Suite:** **16 executed, 16 passed, 0 failed** (1.80s)
  - `tests/test_data_processing.py` — 6/6 passed
  - `tests/test_ml_models.py` — 4/4 passed
  - `tests/test_app_and_db.py` — 6/6 passed
- **Streamlit Live Server:** Started via `./start.sh`, health endpoint `http://localhost:8501/_stcore/health` returned HTTP `200 OK`.
- **Headless Streamlit `AppTest` Verification:** All 7 pages executed with **0 exceptions and 0 errors**. Interactive test caught and fixed a widget `session_state` caching bug on preset buttons in `pages/risk_assessment.py`. Re-verified all 3 presets save to SQLite:
  - Low-Risk Example (`CG-92E890CB`): **13.59%** (`Low Risk`)
  - Moderate-Risk Example (`CG-CF908923`): **45.71%** (`Medium Risk`)
  - High-Risk Example (`CG-357A620D`): **86.66%** (`High Risk`)
- **EDA Notebook Execution:** `notebooks/credit_risk_eda.ipynb` executed end-to-end via `jupyter nbconvert --execute` with real outputs and embedded charts (217 KB).

---

## 6. Incomplete Items & Exact Reasons
1. **Live Browser UI Screenshots (`screenshots/`):** Could **not** be captured automatically because the Chrome remote debugging port (`DevToolsActivePort`) was unavailable in this environment. No fake screenshots were generated. All 8 real publication-quality Matplotlib/Seaborn PNG figures were generated directly from actual data and model outputs in `reports/figures/`.
2. **Primary Dataset (Give Me Some Credit):** Could **not** be downloaded because Kaggle API credentials were absent. Documented fallback **UCI Default of Credit Card Clients** was acquired and used instead.

---

## 7. Known Technical Limitations
- Historical 2005 dataset from a single market (Taiwan credit cards); lacks income, DTI, employment, and external bureau scores.
- Balanced class weights shift predicted probabilities upward (Brier score 0.1755); production systems should apply isotonic/Platt calibration and cost-sensitive thresholds.
- Excluding sensitive demographic columns does not eliminate proxy bias.
- Minor Streamlit 1.68 deprecation notice: `use_container_width` will eventually be replaced by `width="stretch"`.
- Educational prototype only; no regulatory compliance, authentication, or cloud deployment claimed.

---

## 8. How to Run
```bash
cd CreditGuard-Credit-Risk-Prediction
./setup.sh    # creates .venv, installs pinned deps, downloads dataset & checks models
./start.sh    # launches Streamlit at http://localhost:8501
./stop.sh     # stops the server cleanly
.venv/bin/pytest -v
```
