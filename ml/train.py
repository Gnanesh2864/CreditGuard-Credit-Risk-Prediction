"""End-to-end training pipeline for CreditGuard.

Models trained (per specification — intentionally simple and interview-friendly):
1. Logistic Regression (interpretable linear baseline, scaled features, balanced class weights)
2. Random Forest (nonlinear ensemble comparison model, balanced subsample weights)

Split strategy (strictly zero leakage):
- 64% Train (19,200 rows): model fitting & 5-fold Stratified CV hyperparameter selection
- 16% Validation (4,800 rows): model comparison, selection & threshold derivation
- 20% Test (6,000 rows): untouched until final reporting
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from ml.config import (
    ALL_MODEL_FEATURES,
    DEMOGRAPHIC_AUDIT_COLUMNS,
    FEATURE_LABELS,
    FIGURES_DIR,
    MODEL_VERSION,
    MODELS_DIR,
    RANDOM_SEED,
    RAW_FINANCIAL_FEATURES,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from ml.data_loader import prepare_dataset
from ml.evaluate import (
    compute_classification_metrics,
    compute_curve_data,
    derive_risk_band_thresholds,
    find_optimal_f1_threshold,
    run_fairness_audit,
)
from ml.explain import compute_shap_summary_sample, extract_global_importance
from ml.preprocessing import (
    build_logistic_preprocessor,
    build_tree_preprocessor,
    split_dataset,
)


def _save_eda_and_eval_figures(
    clean_df: pd.DataFrame,
    y_test: pd.Series,
    test_probs: dict[str, np.ndarray],
    test_metrics: dict[str, dict[str, Any]],
    selected_name: str,
    global_importance: list[dict[str, Any]],
) -> None:
    """Save clean publication-quality PNG charts into reports/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    navy = "#102a43"
    blue = "#2563eb"
    amber = "#d97706"
    red = "#dc2626"

    # 1. Target class distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = clean_df[TARGET_COLUMN].value_counts().sort_index()
    bars = ax.bar(
        ["Non-Default (0)", "Default (1)"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=[blue, red],
        width=0.55,
    )
    for bar in bars:
        val = int(bar.get_height())
        pct = 100.0 * val / len(clean_df)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 400,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            color=navy,
            fontweight="bold",
        )
    ax.set_title("Actual Target Distribution — Loan Default Next Month", fontsize=12, fontweight="bold", color=navy)
    ax.set_ylabel("Number of Borrowers")
    ax.set_ylim(0, max(counts.values) * 1.18)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Default rate by latest repayment status (pay_0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pay_summary = (
        clean_df.groupby("pay_0")[TARGET_COLUMN]
        .agg(["count", "mean"])
        .reset_index()
    )
    pay_summary = pay_summary[pay_summary["count"] >= 30]
    ax.bar(pay_summary["pay_0"].astype(str), pay_summary["mean"] * 100, color=blue)
    ax.set_title("Observed Default Rate by Latest Repayment Status (pay_0)", fontsize=12, fontweight="bold", color=navy)
    ax.set_xlabel("Repayment Status Code (-2=No Use, -1=Paid Duly, 0=Revolving, >=1=Months Delayed)")
    ax.set_ylabel("Default Rate (%)")
    for idx, row in pay_summary.iterrows():
        ax.text(
            str(int(row["pay_0"])),
            row["mean"] * 100 + 1.5,
            f"{row['mean']*100:.1f}%",
            ha="center",
            fontsize=8.5,
            color=navy,
        )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "default_rate_by_pay0.png", dpi=150)
    plt.close(fig)

    # 3. Correlation heatmap of key financial features + target
    corr_cols = [
        "limit_bal", "pay_0", "pay_2", "pay_3",
        "bill_amt1", "bill_amt2", "pay_amt1", "pay_amt2",
        TARGET_COLUMN,
    ]
    corr = clean_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap — Key Financial Features & Default Target", fontsize=12, fontweight="bold", color=navy)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 4. Credit Limit distribution by Default Status
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label_val, name, col in [(0, "Non-Default (0)", blue), (1, "Default (1)", red)]:
        subset = clean_df.loc[clean_df[TARGET_COLUMN] == label_val, "limit_bal"] / 1000.0
        ax.hist(subset, bins=40, alpha=0.55, density=True, label=name, color=col)
    ax.set_title("Credit Limit Distribution by Default Outcome", fontsize=12, fontweight="bold", color=navy)
    ax.set_xlabel("Credit Limit (Thousand NT$)")
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "credit_limit_distribution.png", dpi=150)
    plt.close(fig)

    # 5. ROC Curves Comparison (Test Set)
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    colors = {"Logistic Regression": amber, "Random Forest": blue}
    for name, probs in test_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        ax.plot(fpr, tpr, lw=2.2, color=colors.get(name, navy), label=f"{name} (ROC-AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Random Chance (0.5000)")
    ax.set_title("Test-Set ROC Curve Comparison", fontsize=12, fontweight="bold", color=navy)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curve_comparison.png", dpi=150)
    plt.close(fig)

    # 6. Precision-Recall Curves Comparison (Test Set)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    baseline = float(np.mean(y_test))
    for name, probs in test_probs.items():
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        ax.plot(rec, prec, lw=2.2, color=colors.get(name, navy), label=f"{name} (PR-AUC = {ap:.4f})")
    ax.axhline(baseline, linestyle="--", color="gray", lw=1.2, label=f"No-Skill Baseline ({baseline:.4f})")
    ax.set_title("Test-Set Precision-Recall Curve Comparison", fontsize=12, fontweight="bold", color=navy)
    ax.set_xlabel("Recall (Default Class)")
    ax.set_ylabel("Precision (Default Class)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "pr_curve_comparison.png", dpi=150)
    plt.close(fig)

    # 7. Selected model Confusion Matrix (Test Set)
    cm_dict = test_metrics[selected_name]["confusion_matrix"]
    cm_arr = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred Non-Default", "Pred Default"],
        yticklabels=["Actual Non-Default", "Actual Default"],
        ax=ax,
        annot_kws={"size": 12, "weight": "bold"},
    )
    ax.set_title(
        f"Confusion Matrix — {selected_name}\n(Test Set, threshold={test_metrics[selected_name]['threshold']:.2f})",
        fontsize=11,
        fontweight="bold",
        color=navy,
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_final.png", dpi=150)
    plt.close(fig)

    # 8. Top 12 Global Feature Importance (Selected Model)
    top_imp = global_importance[:12][::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.barh([item["label"] for item in top_imp], [item["importance"] for item in top_imp], color=blue)
    ax.set_title(f"Top 12 Important Features — {selected_name}", fontsize=12, fontweight="bold", color=navy)
    ax.set_xlabel(top_imp[0]["metric"] if top_imp else "Importance")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


def train_and_evaluate() -> dict[str, Any]:
    """Run the full reproducible CreditGuard training and evaluation pipeline."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/6 Preparing and validating dataset...")
    clean_df, quality_report = prepare_dataset()
    splits = split_dataset(clean_df)
    print(
        f"    Splits -> Train: {len(splits.X_train):,}, "
        f"Val: {len(splits.X_val):,}, Test: {len(splits.X_test):,} "
        f"(Default rate: {splits.y_train.mean()*100:.2f}% / {splits.y_val.mean()*100:.2f}% / {splits.y_test.mean()*100:.2f}%)"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    # ------------------------------------------------------------------
    # Model 1: Logistic Regression (interpretable baseline)
    # ------------------------------------------------------------------
    print("2/6 Training Model 1: Logistic Regression (5-fold CV tuning for C)...")
    lr_candidates = [0.05, 0.2, 1.0]
    lr_cv_results = {}
    best_c = 0.2
    best_lr_cv_auc = -1.0
    for c_val in lr_candidates:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_logistic_preprocessor()),
                (
                    "model",
                    LogisticRegression(
                        C=c_val,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
        scores = cross_val_score(pipe, splits.X_train, splits.y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        mean_auc = float(scores.mean())
        lr_cv_results[str(c_val)] = {"mean_roc_auc": round(mean_auc, 4), "std_roc_auc": round(float(scores.std()), 4)}
        if mean_auc > best_lr_cv_auc:
            best_lr_cv_auc = mean_auc
            best_c = c_val

    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_logistic_preprocessor()),
            (
                "model",
                LogisticRegression(
                    C=best_c,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    lr_pipeline.fit(splits.X_train, splits.y_train)
    print(f"    Best Logistic Regression C={best_c}, 5-fold CV ROC-AUC={best_lr_cv_auc:.4f}")

    # ------------------------------------------------------------------
    # Model 2: Random Forest (nonlinear ensemble comparison model)
    # ------------------------------------------------------------------
    print("3/6 Training Model 2: Random Forest (5-fold CV tuning for depth/leaf size)...")
    rf_configs = [
        {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 15},
        {"n_estimators": 250, "max_depth": 12, "min_samples_leaf": 10},
    ]
    rf_cv_results = {}
    best_rf_cfg = rf_configs[0]
    best_rf_cv_auc = -1.0
    for cfg in rf_configs:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_tree_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        **cfg,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        scores = cross_val_score(pipe, splits.X_train, splits.y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        mean_auc = float(scores.mean())
        key = f"depth={cfg['max_depth']},leaf={cfg['min_samples_leaf']}"
        rf_cv_results[key] = {"mean_roc_auc": round(mean_auc, 4), "std_roc_auc": round(float(scores.std()), 4)}
        if mean_auc > best_rf_cv_auc:
            best_rf_cv_auc = mean_auc
            best_rf_cfg = cfg

    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_tree_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    **best_rf_cfg,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipeline.fit(splits.X_train, splits.y_train)
    print(f"    Best Random Forest {best_rf_cfg}, 5-fold CV ROC-AUC={best_rf_cv_auc:.4f}")

    # ------------------------------------------------------------------
    # Validation comparison & model selection (NO test set peeking!)
    # ------------------------------------------------------------------
    print("4/6 Comparing models on validation set & deriving risk thresholds...")
    models = {
        "Logistic Regression": lr_pipeline,
        "Random Forest": rf_pipeline,
    }
    val_probs: dict[str, np.ndarray] = {}
    val_metrics_default: dict[str, dict[str, Any]] = {}
    val_metrics_tuned: dict[str, dict[str, Any]] = {}
    tuned_thresholds: dict[str, float] = {}

    for name, pipe in models.items():
        probs = pipe.predict_proba(splits.X_val)[:, 1]
        val_probs[name] = probs
        opt_t = find_optimal_f1_threshold(splits.y_val.to_numpy(), probs)
        tuned_thresholds[name] = opt_t
        val_metrics_default[name] = compute_classification_metrics(splits.y_val.to_numpy(), probs, threshold=0.50)
        val_metrics_tuned[name] = compute_classification_metrics(splits.y_val.to_numpy(), probs, threshold=opt_t)

    # Select model using balanced validation composite: ROC-AUC + PR-AUC + F1
    # (tie-break toward Logistic Regression for interpretability)
    def selection_score(m: dict[str, Any]) -> float:
        return 0.40 * m["roc_auc"] + 0.35 * m["pr_auc"] + 0.25 * m["f1_score"]

    selected_name = max(models.keys(), key=lambda n: selection_score(val_metrics_tuned[n]))
    selected_pipeline = models[selected_name]
    risk_thresholds = derive_risk_band_thresholds(splits.y_val.to_numpy(), val_probs[selected_name])
    final_threshold = risk_thresholds["high_risk_min"]

    # ------------------------------------------------------------------
    # Untouched final TEST SET evaluation (run ONCE)
    # ------------------------------------------------------------------
    print(f"5/6 Evaluating both models once on untouched test set (selected: {selected_name})...")
    test_probs: dict[str, np.ndarray] = {}
    test_metrics_tuned: dict[str, dict[str, Any]] = {}
    test_metrics_default: dict[str, dict[str, Any]] = {}
    curves_data: dict[str, Any] = {}

    for name, pipe in models.items():
        probs = pipe.predict_proba(splits.X_test)[:, 1]
        test_probs[name] = probs
        test_metrics_default[name] = compute_classification_metrics(splits.y_test.to_numpy(), probs, threshold=0.50)
        test_metrics_tuned[name] = compute_classification_metrics(
            splits.y_test.to_numpy(), probs, threshold=tuned_thresholds[name]
        )
        curves_data[name] = compute_curve_data(splits.y_test.to_numpy(), probs)

    # Save test probability distribution summary for the Overview dashboard
    selected_test_probs = test_probs[selected_name]
    hist_counts, hist_edges = np.histogram(selected_test_probs, bins=20, range=(0.0, 1.0))
    prob_distribution = {
        "bin_edges": [round(float(x), 3) for x in hist_edges],
        "counts": [int(c) for c in hist_counts],
    }

    # Test-set risk band breakdown (clearly labeled as model-generated predictions)
    low_max = risk_thresholds["low_risk_max"]
    high_min = risk_thresholds["high_risk_min"]
    band_labels = np.where(
        selected_test_probs < low_max,
        "Low Risk",
        np.where(selected_test_probs >= high_min, "High Risk", "Medium Risk"),
    )
    risk_band_summary = {}
    for band in ["Low Risk", "Medium Risk", "High Risk"]:
        mask = band_labels == band
        n_b = int(mask.sum())
        actual_rate = float(splits.y_test.to_numpy()[mask].mean()) if n_b > 0 else 0.0
        risk_band_summary[band] = {
            "count": n_b,
            "pct_of_test_set": round(100.0 * n_b / len(splits.y_test), 2),
            "observed_default_rate_pct": round(actual_rate * 100.0, 2),
        }

    # ------------------------------------------------------------------
    # Explainability & Fairness Audit
    # ------------------------------------------------------------------
    print("6/6 Generating global importance, SHAP summary, fairness audit & figures...")
    lr_importance = extract_global_importance(lr_pipeline, "Logistic Regression")
    rf_importance = extract_global_importance(rf_pipeline, "Random Forest")
    selected_importance = rf_importance if selected_name == "Random Forest" else lr_importance

    shap_summary = compute_shap_summary_sample(selected_pipeline, splits.X_test, max_samples=250)
    fairness_audit = run_fairness_audit(
        splits.audit_test,
        splits.y_test.to_numpy(),
        selected_test_probs,
        threshold=final_threshold,
    )

    # Save trained models
    joblib.dump(lr_pipeline, MODELS_DIR / "logistic_regression.joblib")
    joblib.dump(rf_pipeline, MODELS_DIR / "random_forest.joblib")
    joblib.dump(selected_pipeline, MODELS_DIR / "final_model.joblib")

    # Save structured JSON reports
    selection_rationale = (
        f"{selected_name} was selected based on validation-set balanced performance "
        f"(ROC-AUC={val_metrics_tuned[selected_name]['roc_auc']:.4f}, "
        f"PR-AUC={val_metrics_tuned[selected_name]['pr_auc']:.4f}, "
        f"F1={val_metrics_tuned[selected_name]['f1_score']:.4f}, "
        f"Brier={val_metrics_tuned[selected_name]['brier_score']:.4f}) "
        "rather than accuracy alone. Accuracy can be misleading on imbalanced credit default data."
    )

    metadata: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "dataset_name": quality_report["dataset_name"],
        "dataset_rows": quality_report["cleaned_rows"],
        "split_sizes": {
            "train": int(len(splits.X_train)),
            "validation": int(len(splits.X_val)),
            "test": int(len(splits.X_test)),
        },
        "raw_features": RAW_FINANCIAL_FEATURES,
        "all_model_features": ALL_MODEL_FEATURES,
        "excluded_demographic_columns": DEMOGRAPHIC_AUDIT_COLUMNS,
        "selected_model_name": selected_name,
        "selection_rationale": selection_rationale,
        "decision_threshold": final_threshold,
        "risk_thresholds": risk_thresholds,
        "hyperparameters": {
            "Logistic Regression": {"C": best_c, "class_weight": "balanced", "max_iter": 1000},
            "Random Forest": {**best_rf_cfg, "class_weight": "balanced_subsample"},
        },
        "cv_results": {
            "Logistic Regression": lr_cv_results,
            "Random Forest": rf_cv_results,
        },
    }

    comparison_report = {
        "selected_model_name": selected_name,
        "selection_rationale": selection_rationale,
        "cv_results": metadata["cv_results"],
        "validation_metrics_default_050": val_metrics_default,
        "validation_metrics_tuned": val_metrics_tuned,
        "test_metrics_default_050": test_metrics_default,
        "test_metrics_tuned": test_metrics_tuned,
        "risk_thresholds": risk_thresholds,
        "test_risk_band_summary": risk_band_summary,
        "test_probability_distribution": prob_distribution,
    }

    importance_report = {
        "selected_model_name": selected_name,
        "logistic_regression": lr_importance,
        "random_forest": rf_importance,
        "selected_model_importance": selected_importance,
        "shap_summary": shap_summary,
    }

    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(REPORTS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison_report, f, indent=2)
    with open(REPORTS_DIR / "evaluation_curves.json", "w", encoding="utf-8") as f:
        json.dump(curves_data, f, indent=2)
    with open(REPORTS_DIR / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(importance_report, f, indent=2)
    with open(REPORTS_DIR / "fairness_audit.json", "w", encoding="utf-8") as f:
        json.dump(fairness_audit, f, indent=2)

    _save_eda_and_eval_figures(
        clean_df=clean_df,
        y_test=splits.y_test,
        test_probs=test_probs,
        test_metrics=test_metrics_tuned,
        selected_name=selected_name,
        global_importance=selected_importance,
    )

    print("Training complete! Test-set metrics (tuned thresholds from validation set):")
    for name, m in test_metrics_tuned.items():
        print(
            f"  {name:20s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} "
            f"| Rec={m['recall']:.4f} | F1={m['f1_score']:.4f} "
            f"| ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | Brier={m['brier_score']:.4f}"
        )
    print(f"Risk thresholds: Low < {low_max:.2f} | Medium [{low_max:.2f}, {high_min:.2f}) | High >= {high_min:.2f}")
    return comparison_report


if __name__ == "__main__":
    train_and_evaluate()
