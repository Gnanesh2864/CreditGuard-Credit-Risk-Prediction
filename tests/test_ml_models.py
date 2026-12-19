"""Tests for model training, loading, probabilities, reproducibility, and explanations."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ml.config import RANDOM_SEED, RAW_FINANCIAL_FEATURES, TARGET_COLUMN
from ml.data_loader import load_clean_dataset
from ml.evaluate import compute_classification_metrics
from ml.explain import explain_single_prediction, extract_global_importance
from ml.predict import load_trained_model
from ml.preprocessing import build_logistic_preprocessor, build_tree_preprocessor


def test_saved_models_load_and_output_valid_probabilities():
    sample = load_clean_dataset()[RAW_FINANCIAL_FEATURES].head(25)

    for model_name in [None, "Logistic Regression", "Random Forest"]:
        pipe, meta = load_trained_model(model_name=model_name)
        probs = pipe.predict_proba(sample)[:, 1]
        assert probs.shape == (25,)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.all(np.isfinite(probs))
        assert "risk_thresholds" in meta


def test_logistic_regression_and_random_forest_training_reproducible():
    df = load_clean_dataset().head(600)
    X = df[RAW_FINANCIAL_FEATURES]
    y = df[TARGET_COLUMN]

    lr1 = Pipeline([("preprocessor", build_logistic_preprocessor()), ("model", LogisticRegression(max_iter=500, random_state=RANDOM_SEED))])
    lr2 = Pipeline([("preprocessor", build_logistic_preprocessor()), ("model", LogisticRegression(max_iter=500, random_state=RANDOM_SEED))])
    lr1.fit(X, y)
    lr2.fit(X, y)
    np.testing.assert_allclose(lr1.predict_proba(X.head(10)), lr2.predict_proba(X.head(10)))

    rf1 = Pipeline([("preprocessor", build_tree_preprocessor()), ("model", RandomForestClassifier(n_estimators=20, max_depth=5, random_state=RANDOM_SEED))])
    rf2 = Pipeline([("preprocessor", build_tree_preprocessor()), ("model", RandomForestClassifier(n_estimators=20, max_depth=5, random_state=RANDOM_SEED))])
    rf1.fit(X, y)
    rf2.fit(X, y)
    np.testing.assert_allclose(rf1.predict_proba(X.head(10)), rf2.predict_proba(X.head(10)))


def test_evaluation_metrics_produce_expected_keys():
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 0])
    y_prob = np.array([0.1, 0.2, 0.8, 0.7, 0.4, 0.6, 0.3, 0.55])
    metrics = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    for key in ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "brier_score", "confusion_matrix"]:
        assert key in metrics
    cm = metrics["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == len(y_true)


def test_explanations_work_for_both_models():
    sample = load_clean_dataset()[RAW_FINANCIAL_FEATURES].head(1)
    for model_name in ["Logistic Regression", "Random Forest"]:
        pipe, _ = load_trained_model(model_name=model_name)
        imp = extract_global_importance(pipe, model_name)
        assert len(imp) > 0
        assert "feature" in imp[0] and "importance" in imp[0]

        exp = explain_single_prediction(pipe, sample, top_n=6)
        assert len(exp["top_factors"]) == 6
        assert "associations" in exp["summary_text"]
