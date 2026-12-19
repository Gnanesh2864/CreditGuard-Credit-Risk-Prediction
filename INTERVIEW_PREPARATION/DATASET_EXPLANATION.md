# CreditGuard — Dataset Explanation

## 1. Dataset Used & Fallback Transparency
- **Dataset:** UCI Default of Credit Card Clients (Dataset ID 350)
- **Source:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- **License:** CC BY 4.0
- **Citation:** Yeh, I. C., & Lien, C. H. (2009). *Expert Systems with Applications*, 36(2), 2473–2480.
- **Why this dataset?** The primary requested dataset (*Give Me Some Credit*, Kaggle) requires Kaggle API authentication credentials, which were not present in this environment. As documented in the project instructions, the public UCI dataset was downloaded legitimately as the fallback.

## 2. Dataset Dimensions & Target Distribution
- **Raw shape:** 30,000 rows × 25 columns (1 ID + 23 features + 1 binary target)
- **Cleaned shape:** 30,000 rows × 27 columns (kept original demographic codes as `education_raw` and `marriage_raw` for full audit transparency)
- **Target variable:** `default_payment_next_month`
  - `0` (Non-Default): **23,364** borrowers (**77.88%**)
  - `1` (Default): **6,636** borrowers (**22.12%**)
  - **Imbalance ratio:** **3.521 : 1** (non-default to default)

## 3. Data Quality & Cleaning Findings
- **Missing values:** **0** missing values before and after cleaning.
- **Duplicate IDs:** **0** removed.
- **Duplicate feature+target rows (distinct IDs):** **35** rows detected and documented. We kept them because distinct customer IDs can legitimately share identical zero-balance inactive profiles.
- **Undocumented categorical codes:**
  - `education`: UCI docs define `1=graduate school, 2=university, 3=high school, 4=others`. Found **345** rows with undocumented codes `{0, 5, 6}` → mapped to `4` (others).
  - `marriage`: UCI docs define `1=married, 2=single, 3=others`. Found **54** rows with undocumented code `{0}` → mapped to `3` (others).
- **Negative bill statements:** **1,930** rows contain negative bill amounts (representing overpayments or credit refunds in real banking statements — kept intact).
- **Non-positive credit limits:** **0** rows.
- **Outliers (IQR method, retained because wealthy/high-limit clients are genuine):**
  - `limit_bal`: 167 outliers (0.56%, upper fence NT$525,000)
  - `bill_amt1`: 2,400 outliers (8.00%, upper fence NT$162,389.38)
  - `pay_amt1`: 2,745 outliers (9.15%, upper fence NT$11,015.00)
  - `age`: 272 outliers (0.91%, upper fence 60.5 years)

## 4. Features Used by the Model (19 Raw Financial Features)
| Feature | Meaning |
|---|---|
| `limit_bal` | Total credit limit granted (NT$, individual + supplementary). |
| `pay_0` | Sep 2005 repayment status (`-2`=no use, `-1`=paid duly, `0`=revolving, `1..8`=months delayed). |
| `pay_2`–`pay_6` | Aug to Apr 2005 repayment statuses (same scale). |
| `bill_amt1`–`bill_amt6` | Monthly bill statement amounts, Sep to Apr 2005 (NT$). |
| `pay_amt1`–`pay_amt6` | Previous monthly payment amounts made, Sep to Apr 2005 (NT$). |

> **Excluded Demographic Columns (`sex`, `education`, `marriage`, `age`):** Kept **out** of the model input matrix to avoid directly using protected/demographic attributes in risk scoring. Retained **only** in the separate `audit_*` split for post-training fairness evaluation.

## 5. Engineered Financial Features (12 Row-Wise Derived Features)
All computed strictly inside each borrower's row (zero cross-row leakage):

| Feature | Formula / Calculation | Financial Meaning |
|---|---|---|
| `utilization_latest` | `clip(bill_amt1 / max(limit_bal, 1), -0.5, 5.0)` | Current share of credit line being used. |
| `utilization_mean` | Mean of monthly utilizations across 6 months | Persistent credit stress indicator. |
| `utilization_max` | Max of monthly utilizations across 6 months | Peak utilization spike. |
| `payment_ratio_latest` | `pay_amt1 / bill_amt1` (safe if `bill <= 1`: `1.0` if paid else `0.0`) | Whether borrower clears the bill or pays only a fraction. |
| `payment_ratio_mean` | Mean monthly payment-to-bill ratio (6m) | Average repayment strength. |
| `total_bill_6m` | Sum of `bill_amt1..bill_amt6` | Total 6-month credit exposure billed. |
| `total_paid_6m` | Sum of `pay_amt1..pay_amt6` | Total cash repaid over 6 months. |
| `bill_trend_6m` | `bill_amt1 - bill_amt6` | Positive = growing debt burden; negative = paying down. |
| `net_balance_change` | `total_bill_6m - total_paid_6m` | Cumulative net balance gap over 6 months. |
| `max_delinquency` | Max positive delay code across `pay_0..pay_6` | Worst repayment delay experienced. |
| `num_delayed_months` | Count of months with `pay_x >= 1` | Frequency of late payments. |
| `severe_delay_count` | Count of months with `pay_x >= 2` | Frequency of serious (2+ month) delinquencies. |
