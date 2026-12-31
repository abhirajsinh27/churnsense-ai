"""Inference utilities for single-customer and batch CSV predictions."""

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd

from ml.preprocessing import clean_telco_dataframe
from utils.config import FEATURE_COLUMNS, ID_COLUMN, MODEL_PATH
from utils.helpers import classify_risk


def load_trained_model(model_path: Path = MODEL_PATH) -> Any:
    """Load the saved Scikit-learn pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Run `python -m ml.train` to train and save the model."
        )
    return joblib.load(model_path)


def validate_input_columns(df: pd.DataFrame) -> Tuple[bool, list]:
    """Check whether all required IBM Telco feature columns are present."""
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    return len(missing) == 0, missing


def predict_single_customer(
    customer_data: Dict[str, Any],
    model_pipeline: Any = None,
) -> Dict[str, Any]:
    """Predict churn for a single customer dictionary."""
    pipeline = model_pipeline if model_pipeline is not None else load_trained_model()
    input_df = pd.DataFrame([customer_data])
    cleaned_df = clean_telco_dataframe(input_df, is_training=False)

    is_valid, missing = validate_input_columns(cleaned_df)
    if not is_valid:
        raise ValueError(f"Missing required customer fields: {missing}")

    X = cleaned_df[FEATURE_COLUMNS]
    probability = float(pipeline.predict_proba(X)[0, 1])
    prediction = "Yes" if probability >= 0.5 else "No"

    return {
        "prediction": prediction,
        "probability": probability,
        "risk_category": classify_risk(probability),
    }


def predict_batch_customers(
    df: pd.DataFrame,
    model_pipeline: Any = None,
) -> pd.DataFrame:
    """Validate and predict churn for a batch DataFrame of IBM Telco customers."""
    if df.empty:
        raise ValueError("Uploaded CSV file is empty.")

    cleaned_columns = [col.strip() for col in df.columns]
    working_df = df.copy()
    working_df.columns = cleaned_columns

    is_valid, missing = validate_input_columns(working_df)
    if not is_valid:
        raise ValueError(
            "Incompatible CSV schema. Missing required IBM Telco columns: "
            + ", ".join(missing)
        )

    pipeline = model_pipeline if model_pipeline is not None else load_trained_model()

    # Preserve customerID if present for output traceability, without feeding it to the model
    customer_ids = working_df[ID_COLUMN].copy() if ID_COLUMN in working_df.columns else None

    cleaned_features = clean_telco_dataframe(working_df, is_training=False)
    X = cleaned_features[FEATURE_COLUMNS]

    probabilities = pipeline.predict_proba(X)[:, 1]
    predictions = ["Yes" if p >= 0.5 else "No" for p in probabilities]
    risks = [classify_risk(float(p)) for p in probabilities]

    result_df = working_df.loc[cleaned_features.index].copy()
    if customer_ids is not None and ID_COLUMN not in result_df.columns:
        result_df.insert(0, ID_COLUMN, customer_ids.loc[cleaned_features.index].values)

    result_df["Churn_Prediction"] = predictions
    result_df["Churn_Probability"] = [round(float(p), 4) for p in probabilities]
    result_df["Risk_Category"] = risks
    return result_df
