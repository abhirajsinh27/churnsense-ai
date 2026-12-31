"""Shared helper functions for formatting, styling, and data loading."""

from pathlib import Path
import pandas as pd
import streamlit as st

from utils.config import COLORS, DATASET_PATH, LOW_RISK_THRESHOLD, HIGH_RISK_THRESHOLD


def apply_custom_css() -> None:
    """Apply clean SaaS-style light theme CSS with a deep navy sidebar."""
    st.markdown(
        f"""
        <style>
        /* Main background */
        .stApp {{
            background-color: {COLORS["bg_light"]};
        }}

        /* Deep navy sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {COLORS["navy"]};
            color: #F8FAFC;
        }}
        section[data-testid="stSidebar"] .stMarkdown,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] a {{
            color: #E2E8F0 !important;
        }}
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {{
            color: #FFFFFF !important;
        }}

        /* Metric cards */
        div[data-testid="stMetric"] {{
            background-color: {COLORS["card_bg"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 10px;
            padding: 16px 18px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        div[data-testid="stMetricLabel"] {{
            font-size: 0.85rem;
            font-weight: 600;
            color: {COLORS["slate"]};
        }}
        div[data-testid="stMetricValue"] {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {COLORS["navy"]};
        }}

        /* Clean card container */
        .churn-card {{
            background-color: {COLORS["card_bg"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}

        /* Risk badges */
        .risk-badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
        }}
        .risk-low {{
            background-color: #D1FAE5;
            color: #065F46;
        }}
        .risk-medium {{
            background-color: #FEF3C7;
            color: #92400E;
        }}
        .risk-high {{
            background-color: #FEE2E2;
            color: #991B1B;
        }}

        /* Page header subtitle */
        .page-subtitle {{
            color: {COLORS["slate"]};
            font-size: 1rem;
            margin-top: -8px;
            margin-bottom: 20px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def classify_risk(probability: float) -> str:
    """Map a churn probability (0.0 to 1.0) to Low, Medium, or High risk."""
    if probability < LOW_RISK_THRESHOLD:
        return "Low"
    if probability < HIGH_RISK_THRESHOLD:
        return "Medium"
    return "High"


def format_risk_badge(risk_category: str) -> str:
    """Return an HTML badge string for a risk category."""
    css_class = {
        "Low": "risk-low",
        "Medium": "risk-medium",
        "High": "risk-high",
    }.get(risk_category, "risk-medium")
    return f'<span class="risk-badge {css_class}">{risk_category} Risk</span>'


@st.cache_data(show_spinner=False)
def load_telco_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load and lightly clean the IBM Telco dataset for dashboard analytics."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Run `python ml/download_data.py` or place Telco-Customer-Churn.csv in ml/data/."
        )
    df = pd.read_csv(path)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df
