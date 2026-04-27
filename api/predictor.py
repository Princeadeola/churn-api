"""
Model loading and inference layer.
Isolates all ML logic from the FastAPI routing layer —
the router calls predict(), knows nothing about pipelines or SHAP.
"""

import pandas as pd
import joblib
import json
import os
import logging
from dotenv import load_dotenv

from src.explainer import (
    get_feature_names,
    build_explainer,
    explain_single_prediction,
)

load_dotenv()

logger = logging.getLogger(__name__)

MODEL_DIR = os.getenv("MODEL_DIR", "models")


class Predictor:
    """
    Singleton-style class that loads the model once at startup
    and serves predictions for the lifetime of the API process.
    Loading a joblib model on every request would add ~500ms latency
    per call and is never done in production.
    """

    def __init__(self):
        self.pipeline   = None
        self.explainer  = None
        self.meta       = None
        self.feature_names = None
        self._loaded    = False

    def load(self, sample_df: pd.DataFrame) -> None:
        """
        Load the pipeline, metadata, and build the SHAP explainer.
        Called once at API startup — not on each request.
        sample_df is a small slice of real data used to initialise
        the SHAP TreeExplainer's background distribution.
        """
        pipeline_path = os.path.join(MODEL_DIR, "pipeline_latest.joblib")
        meta_path     = os.path.join(MODEL_DIR, "model_meta.json")

        logger.info(f"Loading pipeline from {pipeline_path}")
        self.pipeline = joblib.load(pipeline_path)

        with open(meta_path) as f:
            self.meta = json.load(f)

        self.feature_names = get_feature_names(self.pipeline)
        self.explainer, _  = build_explainer(self.pipeline, sample_df)

        self._loaded = True
        logger.info(
            f"Model loaded: {self.meta['model_name']} "
            f"| threshold={self.meta['threshold']}"
        )

    def predict(self, customer: dict) -> dict:
        """
        Run inference on a single customer record.
        Converts the dict to a single-row DataFrame — the format
        the sklearn Pipeline expects — then delegates to explain_single_prediction.
        """
        if not self._loaded:
            raise RuntimeError("Predictor not loaded. Call load() first.")

        X = pd.DataFrame([customer])

        result = explain_single_prediction(
            pipeline      = self.pipeline,
            explainer     = self.explainer,
            X_row         = X,
            feature_names = self.feature_names,
            threshold     = self.meta["threshold"],
            top_n         = 3,
        )

        result["model_info"] = {
            "model_name": self.meta["model_name"],
            "threshold":  self.meta["threshold"],
            "auc_roc":    self.meta["test_metrics"]["auc_roc"],
        }

        logger.info(
            f"Prediction: prob={result['churn_probability']:.4f} "
            f"| prediction={result['prediction']} "
            f"| confidence={result['confidence']}"
        )

        return result


# Module-level singleton — imported by main.py
predictor = Predictor()