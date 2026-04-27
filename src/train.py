"""
Full training pipeline: load data, tune hyperparameters with
stratified cross-validation, evaluate all models, select the best,
save pipeline and metadata to disk.
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime
from dotenv import load_dotenv

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.data import load_raw, split
from src.pipeline import make_pipeline, get_models, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.evaluate import (
    evaluate_at_threshold,
    print_metrics,
    plot_confusion_matrix,
    plot_roc_curves,
    plot_precision_recall_curve,
)

import matplotlib.pyplot as plt

load_dotenv()

MODEL_DIR = os.getenv("MODEL_DIR", "models")

# Hyperparameter grids — keys must match pipeline step names
# Format: "stepname__parametername": [values to try]
PARAM_GRIDS = {
    "Logistic Regression": {
        "classifier__C":           [0.01, 0.1, 1.0, 10.0],
        "classifier__solver":      ["lbfgs", "liblinear"],
    },
    "Random Forest": {
        "classifier__n_estimators":     [100, 200],
        "classifier__max_depth":        [4, 6, 8, None],
        "classifier__min_samples_leaf": [1, 2, 4],
    },
    "XGBoost": {
        "classifier__n_estimators":  [100, 200],
        "classifier__max_depth":     [3, 4, 5],
        "classifier__learning_rate": [0.01, 0.05, 0.1],
        "classifier__subsample":     [0.8, 1.0],
    },
}


def tune_model(name: str, pipeline, X_train, y_train) -> tuple:
    """
    Run GridSearchCV with stratified k-fold cross-validation.

    StratifiedKFold preserves the class ratio in every fold —
    essential for imbalanced data where a random fold might contain
    very few positive examples.
    scoring='roc_auc' optimises for ranking ability across all thresholds
    rather than accuracy at a fixed threshold.
    Returns the fitted GridSearchCV object and the best estimator.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAM_GRIDS[name],
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=0,
    )

    print(f"\n[train] Tuning {name}...")
    grid_search.fit(X_train, y_train)

    print(f"[train] Best params: {grid_search.best_params_}")
    print(f"[train] Best CV AUC: {grid_search.best_score_:.4f}")

    return grid_search, grid_search.best_estimator_


def train() -> None:
    """
    Full training run:
    1. Load and split data
    2. Tune each model with GridSearchCV
    3. Evaluate all models on the held-out test set
    4. Select the best model by AUC-ROC
    5. Find the optimal prediction threshold
    6. Save the pipeline, threshold, and metadata to disk
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    print("[train] Loading data...")
    df       = load_raw("data/telco_churn.csv")
    X_train, X_test, y_train, y_test = split(df)

    # ── Tune all three models ─────────────────────────────────────────────────
    models   = get_models()
    results  = []

    for name, clf in models.items():
        pipeline = make_pipeline(clf)
        _, best_pipeline = tune_model(name, pipeline, X_train, y_train)

        # Predict probabilities on the held-out test set
        # predict_proba returns [[prob_class0, prob_class1], ...]
        # We take column 1 — the probability of churn
        y_proba  = best_pipeline.predict_proba(X_test)[:, 1]
        metrics  = evaluate_at_threshold(y_test, y_proba, threshold=0.5)

        print_metrics(name, metrics)

        results.append({
            "name":     name,
            "pipeline": best_pipeline,
            "y_true":   y_test,
            "y_proba":  y_proba,
            "metrics":  metrics,
        })

    # ── Select best model by AUC-ROC ──────────────────────────────────────────
    best = max(results, key=lambda r: r["metrics"]["auc_roc"])
    print(f"\n[train] Best model: {best['name']}  "
          f"(AUC-ROC={best['metrics']['auc_roc']:.4f})")

    # ── Confusion matrices for all models ─────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, r in enumerate(results):
        plot_confusion_matrix(r["y_true"], r["y_proba"], 0.5, r["name"], axes[i])
    plt.tight_layout()
    cm_path = os.path.join(MODEL_DIR, "confusion_matrices.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[train] Confusion matrices saved → {cm_path}")

    # ── ROC curves ────────────────────────────────────────────────────────────
    plot_roc_curves(results, os.path.join(MODEL_DIR, "roc_curves.png"))

    # ── Threshold selection on the best model ─────────────────────────────────
    optimal_threshold = plot_precision_recall_curve(
        best["y_true"],
        best["y_proba"],
        best["name"],
        os.path.join(MODEL_DIR, "precision_recall_curve.png"),
    )

    # ── Final metrics at optimal threshold ────────────────────────────────────
    final_metrics = evaluate_at_threshold(
        best["y_true"], best["y_proba"], threshold=optimal_threshold
    )
    print("\n[train] Final metrics at optimal threshold:")
    print_metrics(best["name"], final_metrics)

    # ── Save pipeline ─────────────────────────────────────────────────────────
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path   = os.path.join(MODEL_DIR, f"pipeline_{timestamp}.joblib")
    latest_path  = os.path.join(MODEL_DIR, "pipeline_latest.joblib")

    joblib.dump(best["pipeline"], model_path)
    joblib.dump(best["pipeline"], latest_path)

    # ── Save metadata ─────────────────────────────────────────────────────────
    meta = {
        "model_name":        best["name"],
        "trained_at":        timestamp,
        "threshold":         round(optimal_threshold, 4),
        "test_metrics":      {k: round(v, 4) for k, v in final_metrics.items()},
        "numeric_features":  NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "train_rows":        len(X_train),
        "test_rows":         len(X_test),
        "train_churn_rate":  round(float(y_train.mean()), 4),
    }

    meta_path = os.path.join(MODEL_DIR, "model_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n[train] Model comparison summary:")
    print(f"{'Model':<22} {'AUC-ROC':>8} {'F1':>8} {'Recall':>8} {'Precision':>10}")
    print("-" * 60)
    for r in sorted(results, key=lambda x: x["metrics"]["auc_roc"], reverse=True):
        marker = " ← winner" if r["name"] == best["name"] else ""
        m = r["metrics"]
        print(f"{r['name']:<22} {m['auc_roc']:>8.4f} {m['f1']:>8.4f} "
              f"{m['recall']:>8.4f} {m['precision']:>10.4f}{marker}")

    print(f"\n[train] Saved pipeline → {model_path}")
    print(f"[train] Saved metadata → {meta_path}")
    print(f"[train] Optimal threshold: {optimal_threshold:.4f}")

    # ── SHAP global importance ────────────────────────────────────────────────
    print("\n[train] Computing SHAP values on test set...")
    from src.explainer import generate_and_save_global_shap
    generate_and_save_global_shap(best["pipeline"], X_test, MODEL_DIR)

    
    print("\n[train] Complete.")


if __name__ == "__main__":
    train()