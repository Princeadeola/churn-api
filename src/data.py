"""
Data loading and preparation. Responsible for reading the raw CSV,
applying the minimal pre-pipeline fixes identified in EDA, and
splitting into train/test sets.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.pipeline import TARGET, DROP_FEATURES


def load_raw(filepath: str) -> pd.DataFrame:
    """
    Load raw CSV and apply the two fixes identified during EDA:
    1. TotalCharges whitespace strings coerced to NaN then filled with 0
    2. Churn encoded from Yes/No strings to 1/0 integers
    These are the only transformations applied outside the Pipeline —
    everything else is handled by the ColumnTransformer.
    """
    df = pd.read_csv(filepath)

    # Fix TotalCharges — whitespace strings exist for tenure=0 customers
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Encode target to binary integer
    df[TARGET] = (df[TARGET] == "Yes").astype(int)

    return df


def split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Split into train and test sets.

    stratify=y ensures both splits contain the same 73.5/26.5 class ratio.
    Without stratify, random sampling could produce a test set with a very
    different ratio — making evaluation metrics unreliable.
    Returns: X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[TARGET] + DROP_FEATURES)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    print(f"[data] Train: {len(X_train):,} rows  |  Test: {len(X_test):,} rows")
    print(f"[data] Train churn rate: {y_train.mean()*100:.1f}%  |  Test churn rate: {y_test.mean()*100:.1f}%")

    return X_train, X_test, y_train, y_test