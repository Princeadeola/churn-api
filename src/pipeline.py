"""
Constructs the sklearn Pipeline used for both training and inference.
The pipeline encapsulates all preprocessing and the classifier in one
serialisable object — guaranteeing identical transformations at training
time and prediction time.
"""

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# Numeric features the pipeline will impute and scale
NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SeniorCitizen",
]

# Categorical features the pipeline will impute and one-hot encode
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# customerID is dropped — unique identifier with zero predictive value
DROP_FEATURES = ["customerID"]

# Target column — not a feature
TARGET = "Churn"


def make_numeric_transformer() -> Pipeline:
    """
    Preprocessing steps for numeric columns.
    Impute missing values with the column median, then scale to unit variance.
    Median imputation is robust to outliers — mean imputation is not.
    """
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])


def make_categorical_transformer() -> Pipeline:
    """
    Preprocessing steps for categorical columns.
    Impute missing values with the most frequent category, then one-hot encode.
    handle_unknown='ignore' prevents errors when a category unseen during
    training appears in a live prediction request.
    """
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])


def make_preprocessor() -> ColumnTransformer:
    """
    ColumnTransformer applies different transformations to different columns.
    remainder='drop' discards any column not explicitly listed — including customerID.
    """
    return ColumnTransformer(transformers=[
        ("num", make_numeric_transformer(),  NUMERIC_FEATURES),
        ("cat", make_categorical_transformer(), CATEGORICAL_FEATURES),
    ], remainder="drop")


def make_pipeline(classifier) -> Pipeline:
    """
    Assemble the full pipeline: preprocessor + classifier.

    The classifier is passed in as an argument so this function can build
    pipelines for any of the three models without code duplication.
    """
    return Pipeline(steps=[
        ("preprocessor", make_preprocessor()),
        ("classifier",   classifier),
    ])


def get_models() -> dict:
    """
    Return the three candidate classifiers with their base configurations.
    Hyperparameters are tuned in train.py via GridSearchCV.
    class_weight='balanced' compensates for the 2.8:1 class imbalance by
    automatically weighting minority class examples more heavily during training.
    """
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            scale_pos_weight=5174 / 1869,  # ratio of negative to positive class
            random_state=42,
            verbosity=0,
            eval_metric="logloss",
        ),
    }