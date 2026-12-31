"""Central configuration constants for ChurnSense AI."""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "ml" / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

DATASET_PATH = DATA_DIR / "Telco-Customer-Churn.csv"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
EVALUATION_PATH = ARTIFACTS_DIR / "model_evaluation.json"

# Dataset download URL (IBM Telco Customer Churn mirror)
DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

# Schema definitions for IBM Telco Customer Churn dataset
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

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

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Categorical choices for the individual prediction form
FEATURE_OPTIONS = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["Fiber optic", "DSL", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

# Risk thresholds for churn probability
LOW_RISK_THRESHOLD = 0.30
HIGH_RISK_THRESHOLD = 0.60

# Theme palette (SaaS Light Theme + Navy Sidebar + Teal/Blue Accents)
COLORS = {
    "navy": "#0F172A",
    "navy_light": "#1E293B",
    "teal": "#0D9488",
    "blue": "#2563EB",
    "slate": "#475569",
    "bg_light": "#F8FAFC",
    "card_bg": "#FFFFFF",
    "border": "#E2E8F0",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
}
