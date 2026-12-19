"""Configuration constants, paths, and feature definitions for CreditGuard.

Dataset used: UCI Default of Credit Card Clients (Dataset ID 350, Yeh & Lien 2009).
Fallback note: Give Me Some Credit (Kaggle) requires Kaggle API credentials, which
were unavailable in this environment. Per specification, the documented public UCI
dataset is used instead.

Responsible AI note:
Sensitive demographic columns (sex, education, marriage, age) are EXCLUDED from
the predictive model inputs and kept ONLY for fairness auditing.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DB_DIR = PROJECT_ROOT / "database"
DB_PATH = DB_DIR / "creditguard.db"

RAW_XLS_FILENAME = "default of credit card clients.xls"
RAW_ZIP_FILENAME = "default_of_credit_card_clients.zip"
UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
)
CLEAN_CSV_PATH = PROCESSED_DATA_DIR / "credit_default_clean.csv"

TARGET_COLUMN = "default_payment_next_month"
ID_COLUMN = "id"

# Demographic columns EXCLUDED from model training (used ONLY for fairness auditing)
DEMOGRAPHIC_AUDIT_COLUMNS = ["sex", "education", "marriage", "age"]

# 19 raw financial input features fed into the model (zero demographic features)
RAW_FINANCIAL_FEATURES = [
    "limit_bal",
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
    "bill_amt1",
    "bill_amt2",
    "bill_amt3",
    "bill_amt4",
    "bill_amt5",
    "bill_amt6",
    "pay_amt1",
    "pay_amt2",
    "pay_amt3",
    "pay_amt4",
    "pay_amt5",
    "pay_amt6",
]

PAY_STATUS_COLS = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
BILL_COLS = [f"bill_amt{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"pay_amt{i}" for i in range(1, 7)]

# 12 engineered financial features (strictly row-wise, zero data leakage)
ENGINEERED_FEATURES = [
    "utilization_latest",
    "utilization_mean",
    "utilization_max",
    "payment_ratio_latest",
    "payment_ratio_mean",
    "total_bill_6m",
    "total_paid_6m",
    "bill_trend_6m",
    "max_delinquency",
    "num_delayed_months",
    "severe_delay_count",
    "net_balance_change",
]

ALL_MODEL_FEATURES = RAW_FINANCIAL_FEATURES + ENGINEERED_FEATURES

# Original UCI column names -> clean snake_case
COLUMN_RENAME_MAP = {
    "ID": "id",
    "LIMIT_BAL": "limit_bal",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marriage",
    "AGE": "age",
    "PAY_0": "pay_0",
    "PAY_1": "pay_0",
    "PAY_2": "pay_2",
    "PAY_3": "pay_3",
    "PAY_4": "pay_4",
    "PAY_5": "pay_5",
    "PAY_6": "pay_6",
    "BILL_AMT1": "bill_amt1",
    "BILL_AMT2": "bill_amt2",
    "BILL_AMT3": "bill_amt3",
    "BILL_AMT4": "bill_amt4",
    "BILL_AMT5": "bill_amt5",
    "BILL_AMT6": "bill_amt6",
    "PAY_AMT1": "pay_amt1",
    "PAY_AMT2": "pay_amt2",
    "PAY_AMT3": "pay_amt3",
    "PAY_AMT4": "pay_amt4",
    "PAY_AMT5": "pay_amt5",
    "PAY_AMT6": "pay_amt6",
    "default payment next month": "default_payment_next_month",
}

FEATURE_LABELS = {
    "limit_bal": "Credit Limit (NT$)",
    "pay_0": "Repayment Status — Sep (Latest)",
    "pay_2": "Repayment Status — Aug",
    "pay_3": "Repayment Status — Jul",
    "pay_4": "Repayment Status — Jun",
    "pay_5": "Repayment Status — May",
    "pay_6": "Repayment Status — Apr",
    "bill_amt1": "Bill Statement — Sep (NT$)",
    "bill_amt2": "Bill Statement — Aug (NT$)",
    "bill_amt3": "Bill Statement — Jul (NT$)",
    "bill_amt4": "Bill Statement — Jun (NT$)",
    "bill_amt5": "Bill Statement — May (NT$)",
    "bill_amt6": "Bill Statement — Apr (NT$)",
    "pay_amt1": "Previous Payment — Sep (NT$)",
    "pay_amt2": "Previous Payment — Aug (NT$)",
    "pay_amt3": "Previous Payment — Jul (NT$)",
    "pay_amt4": "Previous Payment — Jun (NT$)",
    "pay_amt5": "Previous Payment — May (NT$)",
    "pay_amt6": "Previous Payment — Apr (NT$)",
    "utilization_latest": "Latest Credit Utilization Ratio",
    "utilization_mean": "6-Month Avg Credit Utilization",
    "utilization_max": "6-Month Peak Credit Utilization",
    "payment_ratio_latest": "Latest Payment-to-Bill Ratio",
    "payment_ratio_mean": "6-Month Avg Payment-to-Bill Ratio",
    "total_bill_6m": "Total 6-Month Billed Amount",
    "total_paid_6m": "Total 6-Month Paid Amount",
    "bill_trend_6m": "6-Month Bill Change (Sep - Apr)",
    "max_delinquency": "Worst Delay Status (6m)",
    "num_delayed_months": "Months with Any Delay (>=1 mo)",
    "severe_delay_count": "Months with Severe Delay (>=2 mo)",
    "net_balance_change": "Net Balance Change (Billed - Paid)",
}

FEATURE_DESCRIPTIONS = {
    "limit_bal": "Total granted credit limit in NT dollars (individual + supplementary credit).",
    "pay_0": "Sep 2005 repayment status: -2=no use, -1=paid duly, 0=revolving, 1-8=months delayed.",
    "pay_2": "Aug 2005 repayment status (-2 to 8).",
    "pay_3": "Jul 2005 repayment status (-2 to 8).",
    "pay_4": "Jun 2005 repayment status (-2 to 8).",
    "pay_5": "May 2005 repayment status (-2 to 8).",
    "pay_6": "Apr 2005 repayment status (-2 to 8).",
    "bill_amt1": "Bill statement amount in Sep 2005 (NT$). Can be negative for overpayments/credits.",
    "bill_amt2": "Bill statement amount in Aug 2005 (NT$).",
    "bill_amt3": "Bill statement amount in Jul 2005 (NT$).",
    "bill_amt4": "Bill statement amount in Jun 2005 (NT$).",
    "bill_amt5": "Bill statement amount in May 2005 (NT$).",
    "bill_amt6": "Bill statement amount in Apr 2005 (NT$).",
    "pay_amt1": "Amount paid toward the Sep 2005 statement (NT$).",
    "pay_amt2": "Amount paid toward the Aug 2005 statement (NT$).",
    "pay_amt3": "Amount paid toward the Jul 2005 statement (NT$).",
    "pay_amt4": "Amount paid toward the Jun 2005 statement (NT$).",
    "pay_amt5": "Amount paid toward the May 2005 statement (NT$).",
    "pay_amt6": "Amount paid toward the Apr 2005 statement (NT$).",
    "utilization_latest": "bill_amt1 / limit_bal (clipped to [-0.5, 5.0] for numerical stability).",
    "utilization_mean": "Mean monthly credit utilization across the 6 statements.",
    "utilization_max": "Maximum monthly credit utilization across the 6 statements.",
    "payment_ratio_latest": "pay_amt1 / bill_amt1 (safely handled when bill <= 0; clipped to [0, 5]).",
    "payment_ratio_mean": "Mean monthly payment-to-bill ratio over 6 months.",
    "total_bill_6m": "Sum of bill_amt1 through bill_amt6.",
    "total_paid_6m": "Sum of pay_amt1 through pay_amt6.",
    "bill_trend_6m": "bill_amt1 minus bill_amt6 (positive means growing balance).",
    "max_delinquency": "Highest (worst) positive delay code observed in pay_0..pay_6.",
    "num_delayed_months": "Number of months with repayment delay >= 1 month.",
    "severe_delay_count": "Number of months with repayment delay >= 2 months.",
    "net_balance_change": "total_bill_6m minus total_paid_6m.",
}

RANDOM_SEED = 42
TEST_SIZE = 0.20      # 20% untouched final test set (6,000 rows)
VAL_SIZE = 0.20       # 20% of remaining 80% = 16% overall validation set (4,800 rows)
                      # Remaining 64% overall training set (19,200 rows)
MODEL_VERSION = "1.0.0"

RISK_COLORS = {
    "Low Risk": "#059669",      # emerald-600
    "Medium Risk": "#d97706",   # amber-600
    "High Risk": "#dc2626",     # red-600
}
