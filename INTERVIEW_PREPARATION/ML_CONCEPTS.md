# CreditGuard — Machine Learning Concepts (Simple Guide)

Every concept below is tied directly to **how CreditGuard works**.

## 1. Supervised Learning & Binary Classification
We have historical labeled examples: each row is a past borrower, and the label (`y`) is `1` (defaulted next month) or `0` (did not default). Because the target is a discrete category (`0` or `1`), this is **supervised binary classification**.

## 2. Logistic Regression (Baseline Model)
- **How it works:** Computes a weighted linear sum of standardized inputs $z = w_0 + w^T x$, then passes $z$ through the sigmoid function:
  $$P(y=1 \mid x) = \frac{1}{1 + e^{-z}}$$
- **Regularization (`C`):** Prevents overly large coefficients by adding an L2 penalty. Smaller `C` = stronger regularization. In our 5-fold CV, `C=0.2` tied `C=1.0` at mean ROC-AUC **0.7689** with strong stability (`std = 0.0082`).
- **Why use it first?** Fast, interpretable, outputs smooth probabilities, and tells us whether a simple linear model already captures most of the signal.
- **Limitation:** Cannot naturally learn nonlinear interactions (e.g., *high utilization AND 2+ delayed months*) without manual interaction terms.

## 3. Decision Trees & Random Forest (Comparison Model)
- **Decision Tree:** Repeatedly splits data using yes/no rules (e.g., `pay_0 >= 1.5?`) that maximize class purity (lowest Gini impurity).
- **Random Forest:** Builds **200 diverse decision trees** using:
  1. **Bootstrap sampling** (each tree sees a random sample with replacement of the training data).
  2. **Random feature selection** (at each split, only a random subset of features is considered).
- **Ensemble prediction:** Averages the predicted probabilities across all 200 trees, drastically reducing variance/overfitting compared to a single tree.
- **Chosen hyperparameters (5-fold CV):** `n_estimators=200`, `max_depth=8`, `min_samples_leaf=15`, `class_weight="balanced_subsample"`.
- **Why `max_depth=8` beat `max_depth=12`:** Deeper trees started memorizing training noise (CV ROC-AUC 0.7837 vs 0.7862). Constraining depth improved generalization!

## 4. Overfitting vs. Underfitting
- **Underfitting (high bias):** Model is too simple to capture patterns (e.g., shallow tree depth=1 or overly tiny `C`).
- **Overfitting (high variance):** Model memorizes training data and performs worse on new data (e.g., unrestricted Random Forest depth).
- **How CreditGuard controls it:** Stratified train/val/test split, 5-fold CV, L2 regularization (`C=0.2`), bounded tree depth (`max_depth=8`, `min_samples_leaf=15`), and keeping the test set completely locked away until final evaluation.

## 5. Feature Scaling
- Logistic Regression uses gradient-based optimization with L2 penalty, so features measured in NT dollars (`0–1,000,000`) would dominate small codes (`pay_0: -2..8`) without scaling. We wrap `StandardScaler()` inside the Logistic Regression pipeline (fit **only** on training data!).
- Random Forest splits on rank thresholds, so scaling does not affect it — keeping raw units makes tree rules easier to read.

## 6. Class Imbalance
Only **22.12%** of borrowers default (ratio **3.52 : 1**).
If ignored, a model maximizes accuracy by leaning heavily toward predicting `0` (Non-Default).
- **Our solution:** `class_weight="balanced"` (Logistic Regression) and `class_weight="balanced_subsample"` (Random Forest) penalize missing a default more heavily during training, PLUS we tune the classification threshold on the validation set using F1-score instead of blindly keeping `0.50`.

## 7. Cross-Validation & Train/Validation/Test Split
- **64% Train (19,200 rows):** Fit models + run 5-fold Stratified Cross-Validation to pick hyperparameters.
- **16% Validation (4,800 rows):** Compare Logistic Regression vs Random Forest and derive Low/Medium/High risk thresholds.
- **20% Test (6,000 rows):** Untouched until the very end to report unbiased generalization metrics.
- **Data Leakage:** Avoided because feature engineering is strictly row-wise, and imputation/scaling happen *inside* `sklearn.pipeline.Pipeline` fit solely on training folds.
