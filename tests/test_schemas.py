"""
Unit tests for Pydantic request and response schemas.
Verifies that input validation accepts valid data and rejects
invalid data with appropriate errors — before it reaches the model.
"""

import pytest
from pydantic import ValidationError
from api.schemas import CustomerFeatures, PredictionResponse, ChurnFactor


# A complete valid customer record used as baseline across tests
VALID_CUSTOMER = {
    "gender":            "Female",
    "SeniorCitizen":     0,
    "Partner":           "Yes",
    "Dependents":        "No",
    "tenure":            12,
    "Contract":          "Month-to-month",
    "PaperlessBilling":  "Yes",
    "PaymentMethod":     "Electronic check",
    "MonthlyCharges":    65.0,
    "TotalCharges":      780.0,
    "PhoneService":      "Yes",
    "MultipleLines":     "No",
    "InternetService":   "DSL",
    "OnlineSecurity":    "No",
    "OnlineBackup":      "No",
    "DeviceProtection":  "No",
    "TechSupport":       "No",
    "StreamingTV":       "No",
    "StreamingMovies":   "No",
}


class TestCustomerFeatures:
    """Tests for the CustomerFeatures input schema."""

    def test_valid_customer_parses_correctly(self):
        """A complete valid customer record must parse without errors."""
        customer = CustomerFeatures(**VALID_CUSTOMER)
        assert customer.tenure == 12
        assert customer.MonthlyCharges == 65.0

    def test_missing_tenure_raises_validation_error(self):
        """
        tenure is a required field (Field(...)).
        Omitting it must raise a ValidationError, not a KeyError or crash.
        """
        bad = {k: v for k, v in VALID_CUSTOMER.items() if k != "tenure"}
        with pytest.raises(ValidationError):
            CustomerFeatures(**bad)

    def test_missing_contract_raises_validation_error(self):
        """Contract is required — omitting it must raise ValidationError."""
        bad = {k: v for k, v in VALID_CUSTOMER.items() if k != "Contract"}
        with pytest.raises(ValidationError):
            CustomerFeatures(**bad)

    def test_missing_monthly_charges_raises_validation_error(self):
        """MonthlyCharges is required — omitting it must raise ValidationError."""
        bad = {k: v for k, v in VALID_CUSTOMER.items() if k != "MonthlyCharges"}
        with pytest.raises(ValidationError):
            CustomerFeatures(**bad)

    def test_negative_tenure_raises_validation_error(self):
        """
        tenure has ge=0 constraint — negative values must be rejected.
        A customer cannot have negative months of tenure.
        """
        bad = {**VALID_CUSTOMER, "tenure": -1}
        with pytest.raises(ValidationError):
            CustomerFeatures(**bad)

    def test_tenure_above_maximum_raises_validation_error(self):
        """tenure has le=72 constraint — values above 72 must be rejected."""
        bad = {**VALID_CUSTOMER, "tenure": 100}
        with pytest.raises(ValidationError):
            CustomerFeatures(**bad)

    def test_negative_monthly_charges_raises_validation_error(self):
        """MonthlyCharges has ge=0 — negative charges must be rejected."""
        bad = {**VALID_CUSTOMER, "MonthlyCharges": -10.0}
        with pytest.raises(ValidationError):
            CustomerFeatures(**bad)

    def test_optional_fields_have_sensible_defaults(self):
        """
        Fields with defaults must not require explicit values.
        Only tenure, Contract, and MonthlyCharges are required.
        """
        minimal = {
            "tenure":         6,
            "Contract":       "One year",
            "MonthlyCharges": 45.0,
        }
        customer = CustomerFeatures(**minimal)
        assert customer.gender == "Male"
        assert customer.Partner == "No"
        assert customer.SeniorCitizen == 0

    def test_model_dump_returns_all_fields(self):
        """
        model_dump() must return a dict containing all 19 feature fields.
        This is what predictor.predict() receives — missing fields would
        cause KeyError inside the sklearn Pipeline.
        """
        customer = CustomerFeatures(**VALID_CUSTOMER)
        dumped   = customer.model_dump()
        assert len(dumped) == 19
        assert "tenure" in dumped
        assert "Contract" in dumped