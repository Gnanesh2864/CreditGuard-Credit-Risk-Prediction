# CreditGuard — Evaluation Metrics Explained

## 1. Confusion Matrix (Actual Test Set — Random Forest at threshold = 0.55)
Out of **6,000** untouched test borrowers (**1,327** actual defaults, **4,673** actual non-defaults):

|  | Predicted Default (1) | Predicted Non-Default (0) |
|---|---|---|
| **Actual Default (1)** | **TP = 762** *(Caught defaults)* | **FN = 565** *(Missed defaults — credit loss risk)* |
| **Actual Non-Default (0)** | **FP = 720** *(False alarms — lost good customers)* | **TN = 3,953** *(Correct non-defaults)* |

## 2. Metrics With Simple Numerical Calculations (Using Our Real Numbers!)
- **Accuracy** = (TP + TN) / Total = (762 + 3,953) / 6,000 = **78.58%**
- **Precision (Default Class)** = TP / (TP + FP) = 762 / (762 + 720) = **51.42%**
  *Meaning:* When CreditGuard flags a borrower as High Risk, slightly over half actually defaulted.
- **Recall / Sensitivity (Default Class)** = TP / (TP + FN) = 762 / (762 + 565) = **57.42%**
  *Meaning:* CreditGuard catches 57.4% of all actual defaulters in the test set.
- **F1-Score** = 2 × (P × R) / (P + R) = 2 × (0.5142 × 0.5742) / (0.5142 + 0.5742) = **54.25%**
  *Meaning:* Harmonic mean balancing Precision and Recall.
- **False Positive Rate (FPR)** = FP / (FP + TN) = 720 / 4,673 = **15.41%**
- **False Negative Rate (FNR)** = FN / (FN + TP) = 565 / 1,327 = **42.58%**
- **ROC-AUC = 0.7791** (Logistic Regression: **0.7570**)
  *Meaning:* Probability that a randomly picked defaulter gets a higher risk score than a randomly picked non-defaulter. `0.50` = random guessing, `1.00` = perfect ranking.
- **PR-AUC = 0.5562** (Logistic Regression: **0.5216**, No-skill baseline: **0.2212**)
  *Meaning:* Focuses strictly on the minority default class without being inflated by the large number of true negatives.
- **Brier Score = 0.1755** (Logistic Regression: **0.1883**, lower is better)
  *Meaning:* Mean squared error of predicted probabilities vs actual `0/1` outcomes — measures **probability calibration**.

## 3. Why Accuracy Alone Is Misleading in Credit Risk
Suppose a lazy model simply predicts **"Non-Default (0)" for every single borrower**:
- Accuracy = 4,673 / 6,000 = **77.88%** (looks close to our 78.58%!)
- Recall on defaults = **0.00%** (misses all 1,327 defaults — catastrophic for a bank!)

Also notice our **real comparison** at tuned thresholds:
- Logistic Regression Accuracy: **78.55%** | Recall: **51.54%** | ROC-AUC: **0.7570** | PR-AUC: **0.5216**
- Random Forest Accuracy: **78.58%** | Recall: **57.42%** | ROC-AUC: **0.7791** | PR-AUC: **0.5562**

The accuracy difference is only **0.03%**, yet Random Forest catches **78 more actual defaults** (762 vs 684) and improves ROC-AUC by **+0.0221**, PR-AUC by **+0.0346**, and Brier calibration by **−0.0128**!

## 4. How Risk Thresholds Affect Banking Decisions
- Lowering the cutoff (e.g., `0.40`) catches **more** defaults (higher Recall, lower FNR) at the cost of **more** false alarms (lower Precision, higher FPR).
- Raising the cutoff (e.g., `0.70`) reduces false alarms (higher Precision) but misses **more** real defaults.
- In real banking, the threshold is chosen using expected financial profit/loss rather than F1 alone. In CreditGuard, we use **Low < 0.40 | Medium [0.40, 0.55) | High ≥ 0.55** strictly as transparent educational demonstration thresholds derived from validation data.
