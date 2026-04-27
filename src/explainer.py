"""
src/explainer.py

SHAP-based model explainability.
Provides global feature importance and per-prediction explanations
rendered as human-readable factor descriptions for the API response.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import joblib
import json
import os
from dotenv import load_dotenv

load_dotenv()

MODEL_DIR = os.getenv("MODEL_DIR", "models")


def get_feature_names(pipeline) -> list:
    """
    Extract the full list of feature names after preprocessing.
    The ColumnTransformer expands categorical columns into one-hot encoded
    columns — we need the expanded names to label SHAP values correctly.
    """
    preprocessor = pipeline.named_steps["preprocessor"]

    # Numeric feature names are unchanged after scaling
    num_features = list(preprocessor.transformers_[0][2])

    # Categorical feature names are expanded by OneHotEncoder
    ohe          = preprocessor.transformers_[1][1].named_steps["encoder"]
    cat_features = ohe.get_feature_names_out(
        preprocessor.transformers_[1][2]
    ).tolist()

    return num_features + cat_features


def build_explainer(pipeline, X_sample: pd.DataFrame):
    """
    Build a SHAP TreeExplainer for the fitted XGBoost pipeline.

    Operates on the transformed feature space — SHAP needs the same
    numerical matrix the classifier was trained on, not raw strings.
    Returns (explainer, X_transformed) as a tuple.
    """
    preprocessor  = pipeline.named_steps["preprocessor"]
    classifier    = pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(X_sample)

    # Use the underlying booster for compatibility across shap versions
    try:
        booster   = classifier.get_booster()
        explainer = shap.TreeExplainer(booster)
    except Exception:
        explainer = shap.TreeExplainer(classifier)

    return explainer, X_transformed


def compute_shap_values(explainer, X_transformed: np.ndarray) -> np.ndarray:
    """
    Compute SHAP values for the transformed feature matrix.

    shap.TreeExplainer.shap_values() returns a 2D array of shape
    (n_samples, n_features) for binary classification with XGBoost.
    Normalises output across shap versions that return a list vs array.
    """
    shap_values = explainer.shap_values(X_transformed)

    # Normalise: some shap versions return list [neg_class, pos_class]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    # Ensure 2D — single row comes back as 1D in some versions
    if shap_values.ndim == 1:
        shap_values = shap_values.reshape(1, -1)

    return shap_values


def plot_global_importance(
    shap_values: np.ndarray,
    X_transformed: np.ndarray,
    feature_names: list,
    output_path: str,
) -> None:
    """
    Beeswarm plot showing global feature importance across all customers.
    Each dot is one customer. X-axis = SHAP value (impact on prediction).
    Color = feature value (red=high, blue=low).
    Features sorted by mean absolute SHAP value — most important at top.
    """
    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        show=False,
        max_display=15,
    )
    plt.title("Global feature importance (SHAP beeswarm)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[explainer] Global SHAP plot saved → {output_path}")


def explain_single_prediction(
    pipeline,
    explainer,
    X_row: pd.DataFrame,
    feature_names: list,
    threshold: float,
    top_n: int = 3,
) -> dict:
    """
    Generate a human-readable explanation for one customer prediction.

    Returns a dict containing churn_probability, prediction, confidence,
    and top_factors — the top_n features driving this specific prediction.
    """
    preprocessor  = pipeline.named_steps["preprocessor"]
    X_transformed = preprocessor.transform(X_row)

    shap_values   = compute_shap_values(explainer, X_transformed)
    row_shap      = shap_values[0]

    # Churn probability from the full pipeline
    churn_prob = float(pipeline.predict_proba(X_row)[0, 1])
    prediction = churn_prob >= threshold

    # Confidence label based on probability distance from 0.5
    distance = abs(churn_prob - 0.5)
    if distance >= 0.3:
        confidence = "high"
    elif distance >= 0.15:
        confidence = "medium"
    else:
        confidence = "low"

    # Rank features by absolute SHAP value — largest contribution first
    shap_series  = pd.Series(row_shap, index=feature_names)
    top_features = shap_series.abs().nlargest(top_n).index.tolist()

    top_factors = []
    for feat in top_features:
        shap_val   = float(shap_series[feat])
        feat_idx   = feature_names.index(feat)
        raw_val    = float(X_transformed[0, feat_idx])
        direction  = "increases" if shap_val > 0 else "decreases"
        pct_impact = abs(shap_val) * 100

        top_factors.append({
            "feature":    feat,
            "direction":  direction,
            "impact_pct": round(pct_impact, 1),
            "raw_value":  round(raw_val, 4),
            "description": (
                f"{feat.replace('_', ' ')} {direction} "
                f"churn risk by {pct_impact:.1f}%"
            ),
        })

    return {
        "churn_probability": round(churn_prob, 4),
        "prediction":        bool(prediction),
        "confidence":        confidence,
        "top_factors":       top_factors,
    }


def generate_and_save_global_shap(
    pipeline,
    X_test: pd.DataFrame,
    output_dir: str,
) -> None:
    """
    Compute SHAP values on the test set and save the global beeswarm plot.
    Called from train.py after model selection.
    """
    feature_names            = get_feature_names(pipeline)
    explainer, X_transformed = build_explainer(pipeline, X_test)
    shap_values              = compute_shap_values(explainer, X_transformed)

    plot_global_importance(
        shap_values,
        X_transformed,
        feature_names,
        os.path.join(output_dir, "shap_global.png"),
    )

    # Ranked feature importance table by mean absolute SHAP value
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    importance_path = os.path.join(output_dir, "shap_importance.csv")
    importance_df.to_csv(importance_path, index=False)
    print(f"[explainer] Feature importance table saved → {importance_path}")
    print("\n[explainer] Top 10 features by mean |SHAP|:")
    print(importance_df.head(10).to_string(index=False))