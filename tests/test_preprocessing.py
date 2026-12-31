"""Unit tests for data cleaning, splitting, preprocessing, and prediction."""

import pandas as pd

from ml.predict import validate_input_columns
from ml.preprocessing import (
    build_preprocessor,
    clean_telco_dataframe,
    split_features_and_target,
)
from utils.config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN


def _make_sample_df() -> pd.DataFrame:
    """Create a small valid IBM Telco-compatible DataFrame for testing."""
    rows = []
    for i in range(10):
        rows.append(
            {
                "customerID": f"CUST-{i:04d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": 0 if i < 7 else 1,
                "Partner": "Yes" if i % 2 == 0 else "No",
                "Dependents": "No",
                "tenure": i * 3 + 1,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if i % 2 == 0 else "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if i < 6 else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 55.0 + i * 4.5,
                "TotalCharges": " " if i == 0 else str((i * 3 + 1) * 60.0),
                "Churn": "Yes" if i < 3 else "No",
            }
        )
    return pd.DataFrame(rows)


def test_clean_telco_dataframe_drops_id_and_converts_total_charges():
    df = _make_sample_df()
    # Add an exact duplicate row to verify duplicate removal
    df_with_dup = pd.concat([df, df.iloc[[1]]], ignore_index=True)

    cleaned = clean_telco_dataframe(df_with_dup, is_training=True)

    assert ID_COLUMN not in cleaned.columns
    assert len(cleaned) == 10
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned["TotalCharges"].isna().sum() == 1


def test_split_features_and_target_stratified():
    df = clean_telco_dataframe(_make_sample_df(), is_training=True)
    X_train, X_test, y_train, y_test = split_features_and_target(df, test_size=0.3)

    assert list(X_train.columns) == FEATURE_COLUMNS
    assert TARGET_COLUMN not in X_train.columns
    assert len(X_train) + len(X_test) == len(df)
    assert set(y_train.unique()).issubset({0, 1})
    assert set(y_test.unique()).issubset({0, 1})


def test_build_preprocessor_transforms_without_nans():
    df = clean_telco_dataframe(_make_sample_df(), is_training=True)
    X_train, X_test, _, _ = split_features_and_target(df, test_size=0.3)

    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    assert X_train_transformed.shape[0] == len(X_train)
    assert X_test_transformed.shape[0] == len(X_test)
    assert not pd.isna(X_train_transformed).any()
    assert not pd.isna(X_test_transformed).any()


def test_validate_input_columns_detects_missing():
    df = _make_sample_df().drop(columns=["Contract", "MonthlyCharges"])
    is_valid, missing = validate_input_columns(df)

    assert is_valid is False
    assert "Contract" in missing
    assert "MonthlyCharges" in missing
