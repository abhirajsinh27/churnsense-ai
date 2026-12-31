"""Data cleaning, splitting, and Scikit-learn preprocessing pipeline."""

from typing import Tuple
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)


def clean_telco_dataframe(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """Clean raw IBM Telco data: strip text, convert TotalCharges, drop duplicates.

    Args:
        df: Input DataFrame matching the IBM Telco schema.
        is_training: If True, also validates and cleans the target column `Churn`.

    Returns:
        Cleaned copy of the DataFrame without `customerID`.
    """
    cleaned = df.copy()

    # Strip whitespace from column names
    cleaned.columns = [col.strip() for col in cleaned.columns]

    # Remove exact duplicate rows before dropping ID
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Exclude customerID from modeling features
    if ID_COLUMN in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COLUMN])

    # Strip whitespace from string/object columns
    object_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()
        cleaned.loc[cleaned[col].isin(["", "nan", "None"]), col] = pd.NA

    # Convert TotalCharges to numeric (blank strings become NaN and are imputed in pipeline)
    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")

    # Ensure numeric columns are numeric
    for col in NUMERIC_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if is_training:
        if TARGET_COLUMN not in cleaned.columns:
            raise ValueError(f"Target column '{TARGET_COLUMN}' is missing from dataset.")
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
        # Drop duplicate feature+target records after ID removal
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    return cleaned


def split_features_and_target(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Separate features/target and perform stratified train/test split."""
    missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_features:
        raise ValueError(f"Dataset is missing required feature columns: {missing_features}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].map({"No": 0, "Yes": 1})

    if y.isna().any():
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' must contain only 'Yes' and 'No' values."
        )

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_preprocessor() -> ColumnTransformer:
    """Build a ColumnTransformer for numerical scaling and categorical encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor
