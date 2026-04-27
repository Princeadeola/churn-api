"""
Unit tests for the data loading and preprocessing pipeline.
These tests run against the actual data file and saved pipeline —
they verify that the preprocessing produces valid, correctly shaped output.
"""

import pytest
import numpy as np
import pandas as pd

from src.data import load_raw, split
from src.pipeline import make_pipeline, TARGET


@pytest.fixture(scope="module")
def raw_df():
    return load_raw("data/telco_churn.csv")


@pytest.fixture(scope="module")
def split_data(raw_df):
    return split(raw_df)


@pytest.fixture(scope="module")
def fitted_pipeline(split_data):
    X_train, _, y_train, _ = split_data
    from sklearn.linear_model import LogisticRegression
    pipeline = make_pipeline(LogisticRegression(max_iter=200, random_state=42))
    pipeline.fit(X_train, y_train)
    return pipeline


class TestDataLoading:

    def test_shape(self, raw_df):
        # Dataset must have exactly 7043 rows and 21 columns
        assert raw_df.shape == (7043, 21)

    def test_target_is_binary(self, raw_df):
        # Churn column must contain only 0 and 1 after encoding
        assert set(raw_df[TARGET].unique()) == {0, 1}

    def test_total_charges_is_numeric(self, raw_df):
        # TotalCharges must be float64 after coercion — not object
        assert raw_df["TotalCharges"].dtype == np.float64

    def test_no_nulls_after_loading(self, raw_df):
        # load_raw() must produce a DataFrame with zero null values
        assert raw_df.isnull().sum().sum() == 0

    def test_stratified_split_preserves_churn_rate(self, split_data):
        # Both splits must have churn rates within 1% of original
        X_train, X_test, y_train, y_test = split_data
        original_rate = 0.265
        assert abs(y_train.mean() - original_rate) < 0.01
        assert abs(y_test.mean()  - original_rate) < 0.01

    def test_split_sizes(self, split_data):
        # Train = 80%, test = 20% of total rows
        X_train, X_test, _, _ = split_data
        total = len(X_train) + len(X_test)
        assert abs(len(X_train) / total - 0.8) < 0.01
        assert abs(len(X_test)  / total - 0.2) < 0.01


class TestPipeline:

    def test_pipeline_fits_without_error(self, fitted_pipeline):
        # Pipeline must fit without raising any exception
        assert fitted_pipeline is not None

    def test_output_shape(self, fitted_pipeline, split_data):
        # 4 numeric + 41 one-hot encoded categorical = 45 features
        X_train, _, _, _ = split_data
        preprocessor  = fitted_pipeline.named_steps["preprocessor"]
        X_transformed = preprocessor.transform(X_train)
        assert X_transformed.shape[0] == len(X_train)
        assert X_transformed.shape[1] == 45

    def test_no_nan_in_transformed_output(self, fitted_pipeline, split_data):
        # Transformed feature matrix must contain no NaN values
        X_train, _, _, _ = split_data
        preprocessor  = fitted_pipeline.named_steps["preprocessor"]
        X_transformed = preprocessor.transform(X_train)
        assert not np.isnan(X_transformed).any()

    def test_no_infinite_values(self, fitted_pipeline, split_data):
        # Transformed features must contain no infinite values
        X_train, _, _, _ = split_data
        preprocessor  = fitted_pipeline.named_steps["preprocessor"]
        X_transformed = preprocessor.transform(X_train)
        assert np.isfinite(X_transformed).all()

    def test_probabilities_in_valid_range(self, fitted_pipeline, split_data):
        # All predicted probabilities must be between 0 and 1
        _, X_test, _, _ = split_data
        probas = fitted_pipeline.predict_proba(X_test)[:, 1]
        assert probas.min() >= 0.0
        assert probas.max() <= 1.0

    def test_unknown_category_handled_gracefully(self, fitted_pipeline):
        # Pipeline must not crash on unseen category values
        # handle_unknown='ignore' in OneHotEncoder encodes them as all zeros
        X_unknown = pd.DataFrame([{
            "tenure":           12,
            "MonthlyCharges":   55.0,
            "TotalCharges":     660.0,
            "SeniorCitizen":    0,
            "gender":           "Unknown_gender",
            "Partner":          "Yes",
            "Dependents":       "No",
            "PhoneService":     "Yes",
            "MultipleLines":    "No",
            "InternetService":  "DSL",
            "OnlineSecurity":   "Yes",
            "OnlineBackup":     "No",
            "DeviceProtection": "No",
            "TechSupport":      "No",
            "StreamingTV":      "No",
            "StreamingMovies":  "No",
            "Contract":         "One year",
            "PaperlessBilling": "No",
            "PaymentMethod":    "Mailed check",
        }])
        proba = fitted_pipeline.predict_proba(X_unknown)[:, 1]
        assert 0.0 <= proba[0] <= 1.0