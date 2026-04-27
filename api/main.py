"""
FastAPI application entry point.
Defines the three endpoints: /health, /docs (automatic), /predict.
All ML logic is delegated to api/predictor.py — this file only
handles HTTP routing, request parsing, and response formatting.
"""

import logging
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException

from api.schemas import CustomerFeatures, PredictionResponse, HealthResponse
from api.predictor import predictor
from src.data import load_raw

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan handler — runs startup logic before the server
    begins accepting requests, and teardown logic on shutdown.
    Loading the model here guarantees the first request is never slow.
    """
    logger.info("Starting up — loading model...")

    # Load a small sample from the dataset to initialise the SHAP explainer
    df      = load_raw("data/telco_churn.csv")
    sample  = df.drop(columns=["Churn", "customerID"]).head(100)

    predictor.load(sample)
    logger.info("Model loaded. API ready.")

    yield  # Server runs here — everything after yield is teardown

    logger.info("Shutting down.")


app = FastAPI(
    title="Churn Prediction API",
    description=(
        "Predicts the probability that a telecom customer will churn "
        "in the next 30 days, with SHAP-powered explanations of the "
        "top factors driving each prediction."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health() -> HealthResponse:
    """
    Liveness check endpoint.
    Returns 200 with model metadata when the service is healthy.
    Returns 503 if the model failed to load.
    """
    if not predictor._loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return HealthResponse(
        status="ok",
        model_name=predictor.meta["model_name"],
        threshold=predictor.meta["threshold"],
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(customer: CustomerFeatures) -> PredictionResponse:
    """
    Predict churn probability for a single customer.

    Accepts a JSON body matching the CustomerFeatures schema.
    Returns churn probability, binary prediction, confidence level,
    and the top 3 SHAP factors driving the prediction.

    Raises 422 automatically if the request body fails schema validation.
    Raises 500 if prediction fails for an unexpected reason.
    """
    try:
        result = predictor.predict(customer.model_dump())
        return PredictionResponse(**result)
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))