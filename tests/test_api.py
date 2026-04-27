"""
Integration tests for the FastAPI endpoints.
Uses httpx.AsyncClient to send real HTTP requests to the app
without needing a running server — TestClient handles this.
FastAPI's TestClient runs the full application in-process.
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture(scope="module")
def client():
    """
    TestClient wraps the FastAPI app and handles the full lifespan —
    including model loading in the startup event.
    scope='module' loads the model once for all tests in this file.
    """
    with TestClient(app) as c:
        yield c


VALID_PAYLOAD = {
    "gender":            "Female",
    "SeniorCitizen":     0,
    "Partner":           "Yes",
    "Dependents":        "No",
    "tenure":            2,
    "Contract":          "Month-to-month",
    "PaperlessBilling":  "Yes",
    "PaymentMethod":     "Electronic check",
    "MonthlyCharges":    85.50,
    "TotalCharges":      171.0,
    "PhoneService":      "Yes",
    "MultipleLines":     "No",
    "InternetService":   "Fiber optic",
    "OnlineSecurity":    "No",
    "OnlineBackup":      "No",
    "DeviceProtection":  "No",
    "TechSupport":       "No",
    "StreamingTV":       "Yes",
    "StreamingMovies":   "No",
}


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_health_returns_200(self, client):
        """Health endpoint must return HTTP 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_structure(self, client):
        """Health response must contain status, model_name, threshold."""
        response = client.get("/health")
        data     = response.json()
        assert data["status"] == "ok"
        assert "model_name" in data
        assert "threshold" in data

    def test_health_threshold_is_valid(self, client):
        """Threshold must be a float between 0 and 1."""
        response  = client.get("/health")
        threshold = response.json()["threshold"]
        assert 0.0 < threshold < 1.0


class TestPredictEndpoint:
    """Tests for POST /predict."""

    def test_valid_request_returns_200(self, client):
        """A valid customer payload must return HTTP 200."""
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200

    def test_response_contains_required_fields(self, client):
        """Response must contain all four required top-level fields."""
        response = client.post("/predict", json=VALID_PAYLOAD)
        data     = response.json()
        assert "churn_probability" in data
        assert "prediction" in data
        assert "confidence" in data
        assert "top_factors" in data

    def test_probability_in_valid_range(self, client):
        """Churn probability must be between 0.0 and 1.0 inclusive."""
        response    = client.post("/predict", json=VALID_PAYLOAD)
        probability = response.json()["churn_probability"]
        assert 0.0 <= probability <= 1.0

    def test_prediction_is_boolean(self, client):
        """Prediction field must be a boolean, not a string or integer."""
        response   = client.post("/predict", json=VALID_PAYLOAD)
        prediction = response.json()["prediction"]
        assert isinstance(prediction, bool)

    def test_confidence_is_valid_label(self, client):
        """Confidence must be one of the three defined labels."""
        response   = client.post("/predict", json=VALID_PAYLOAD)
        confidence = response.json()["confidence"]
        assert confidence in {"high", "medium", "low"}

    def test_top_factors_has_three_items(self, client):
        """Response must contain exactly 3 SHAP factor explanations."""
        response = client.post("/predict", json=VALID_PAYLOAD)
        factors  = response.json()["top_factors"]
        assert len(factors) == 3

    def test_each_factor_has_required_fields(self, client):
        """Each factor must contain feature, direction, impact_pct, description."""
        response = client.post("/predict", json=VALID_PAYLOAD)
        for factor in response.json()["top_factors"]:
            assert "feature"     in factor
            assert "direction"   in factor
            assert "impact_pct"  in factor
            assert "description" in factor

    def test_direction_is_valid(self, client):
        """Each factor direction must be either increases or decreases."""
        response = client.post("/predict", json=VALID_PAYLOAD)
        for factor in response.json()["top_factors"]:
            assert factor["direction"] in {"increases", "decreases"}

    def test_high_risk_customer_predicted_as_churn(self, client):
        """
        The deliberately high-risk customer profile must be predicted
        as churn=True with high confidence.
        This is a behavioural regression test — if the model changes
        dramatically, this test will catch it.
        """
        response = client.post("/predict", json=VALID_PAYLOAD)
        data     = response.json()
        assert data["prediction"] is True
        assert data["churn_probability"] > 0.7

    def test_low_risk_customer_predicted_as_no_churn(self, client):
        """
        A clearly low-risk customer (long tenure, two-year contract)
        must be predicted as churn=False.
        """
        low_risk = {**VALID_PAYLOAD,
                    "tenure": 60,
                    "Contract": "Two year",
                    "MonthlyCharges": 25.0,
                    "InternetService": "DSL",
                    "OnlineSecurity": "Yes",
                    "TechSupport": "Yes"}
        response = client.post("/predict", json=low_risk)
        data     = response.json()
        assert data["prediction"] is False
        assert data["churn_probability"] < 0.4

    def test_missing_required_field_returns_422(self, client):
        """
        A request missing a required field must return HTTP 422
        Unprocessable Entity — Pydantic validation error.
        The model must never be called with invalid input.
        """
        bad_payload = {k: v for k, v in VALID_PAYLOAD.items()
                       if k != "tenure"}
        response    = client.post("/predict", json=bad_payload)
        assert response.status_code == 422

    def test_invalid_tenure_type_returns_422(self, client):
        """A string value for a numeric field must return HTTP 422."""
        bad_payload = {**VALID_PAYLOAD, "tenure": "two months"}
        response    = client.post("/predict", json=bad_payload)
        assert response.status_code == 422

    def test_tenure_out_of_range_returns_422(self, client):
        """A tenure value above the maximum (72) must return HTTP 422."""
        bad_payload = {**VALID_PAYLOAD, "tenure": 999}
        response    = client.post("/predict", json=bad_payload)
        assert response.status_code == 422

    def test_empty_body_returns_422(self, client):
        """An empty request body must return HTTP 422."""
        response = client.post("/predict", json={})
        assert response.status_code == 422