"""
Pydantic models defining the shape of API request and response bodies.
FastAPI uses these for automatic input validation, serialisation,
and OpenAPI documentation generation.
"""

from pydantic import BaseModel, Field
from typing import Optional


class CustomerFeatures(BaseModel):
    """
    Input schema — mirrors the raw feature columns in the dataset.
    Optional fields have defaults matching the most common value
    so the API remains callable with partial customer records.
    All field descriptions appear in the auto-generated /docs page.
    """

    # Demographic features
    gender:        str   = Field("Male",  description="Customer gender: Male or Female")
    SeniorCitizen: int   = Field(0,       description="1 if senior citizen, 0 otherwise")
    Partner:       str   = Field("No",    description="Has a partner: Yes or No")
    Dependents:    str   = Field("No",    description="Has dependents: Yes or No")

    # Account features
    tenure:        float = Field(...,     description="Months as a customer", ge=0, le=72)
    Contract:      str   = Field(...,     description="Contract type: Month-to-month, One year, Two year")
    PaperlessBilling: str = Field("Yes",  description="Paperless billing: Yes or No")
    PaymentMethod: str   = Field("Electronic check", description="Payment method")
    MonthlyCharges: float = Field(...,    description="Monthly bill amount in USD", ge=0)
    TotalCharges:  float = Field(0.0,    description="Total amount billed to date in USD", ge=0)

    # Service features
    PhoneService:    str = Field("Yes", description="Has phone service: Yes or No")
    MultipleLines:   str = Field("No",  description="Has multiple lines: Yes, No, or No phone service")
    InternetService: str = Field("DSL", description="Internet service type: DSL, Fiber optic, or No")
    OnlineSecurity:  str = Field("No",  description="Has online security: Yes, No, or No internet service")
    OnlineBackup:    str = Field("No",  description="Has online backup: Yes, No, or No internet service")
    DeviceProtection: str = Field("No", description="Has device protection: Yes, No, or No internet service")
    TechSupport:     str = Field("No",  description="Has tech support: Yes, No, or No internet service")
    StreamingTV:     str = Field("No",  description="Has streaming TV: Yes, No, or No internet service")
    StreamingMovies: str = Field("No",  description="Has streaming movies: Yes, No, or No internet service")

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 2,
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 85.50,
                "TotalCharges": 171.0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
            }
        }
    }

class ChurnFactor(BaseModel):
    """One feature's contribution to the churn prediction."""
    feature:     str
    direction:   str
    impact_pct:  float
    raw_value:   float
    description: str


class PredictionResponse(BaseModel):
    """
    Output schema returned by POST /predict.
    churn_probability: raw model probability (0.0 to 1.0)
    prediction: True if probability >= threshold, False otherwise
    confidence: high / medium / low based on distance from 0.5
    top_factors: top 3 SHAP-derived reasons for this prediction
    model_info: metadata about the model that made this prediction
    """
    churn_probability: float
    prediction:        bool
    confidence:        str
    top_factors:       list[ChurnFactor]
    model_info:        dict


class HealthResponse(BaseModel):
    """Response schema for GET /health."""
    status:     str
    model_name: str
    threshold:  float