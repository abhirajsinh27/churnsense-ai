"""Reusable KPI metric row components."""

import pandas as pd
import streamlit as st


def render_overview_kpis(df: pd.DataFrame) -> None:
    """Render the 4 main KPI cards for the Overview dashboard."""
    total_customers = len(df)
    churned_customers = int((df["Churn"] == "Yes").sum())
    retained_customers = int((df["Churn"] == "No").sum())
    churn_rate = (churned_customers / total_customers * 100) if total_customers else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned_customers:,}")
    col3.metric("Churn Rate", f"{churn_rate:.1f}%")
    col4.metric("Retained Customers", f"{retained_customers:,}")


def render_batch_kpis(result_df: pd.DataFrame) -> None:
    """Render summary KPIs for Batch Prediction results."""
    total = len(result_df)
    predicted_churn = int((result_df["Churn_Prediction"] == "Yes").sum())
    high_risk = int((result_df["Risk_Category"] == "High").sum())
    avg_prob = float(result_df["Churn_Probability"].mean() * 100) if total else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers Scored", f"{total:,}")
    col2.metric("Predicted Churners", f"{predicted_churn:,}")
    col3.metric("High Risk Customers", f"{high_risk:,}")
    col4.metric("Avg. Churn Probability", f"{avg_prob:.1f}%")
