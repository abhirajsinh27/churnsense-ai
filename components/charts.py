"""Reusable Plotly chart builders for ChurnSense AI."""

from typing import Any, Dict, List
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.config import COLORS


def _apply_clean_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply consistent SaaS-style light layout to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=COLORS["navy"])),
        paper_bgcolor=COLORS["card_bg"],
        plot_bgcolor=COLORS["card_bg"],
        font=dict(color=COLORS["navy"], size=12),
        height=height,
        margin=dict(l=24, r=24, t=52, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_churn_distribution(df: pd.DataFrame) -> go.Figure:
    """Bar/donut chart of Churn vs Retained customers."""
    counts = df["Churn"].value_counts().reset_index()
    counts.columns = ["Churn", "Count"]
    counts["Label"] = counts["Churn"].map({"No": "Retained", "Yes": "Churned"})

    fig = px.pie(
        counts,
        names="Label",
        values="Count",
        hole=0.52,
        color="Label",
        color_discrete_map={"Retained": COLORS["teal"], "Churned": COLORS["danger"]},
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _apply_clean_layout(fig, "Customer Churn Distribution")


def plot_contract_churn(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of customer contract type vs churn status."""
    grouped = (
        df.groupby(["Contract", "Churn"], as_index=False)
        .size()
        .rename(columns={"size": "Customers"})
    )
    fig = px.bar(
        grouped,
        x="Contract",
        y="Customers",
        color="Churn",
        barmode="group",
        color_discrete_map={"No": COLORS["blue"], "Yes": COLORS["danger"]},
    )
    return _apply_clean_layout(fig, "Churn by Contract Type")


def plot_monthly_charges_by_churn(df: pd.DataFrame) -> go.Figure:
    """Box plot comparing Monthly Charges for churned vs retained customers."""
    fig = px.box(
        df,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        color_discrete_map={"No": COLORS["teal"], "Yes": COLORS["danger"]},
        labels={"Churn": "Churned", "MonthlyCharges": "Monthly Charges ($)"},
    )
    return _apply_clean_layout(fig, "Monthly Charges Distribution by Churn")


def plot_tenure_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram of customer tenure split by churn status."""
    fig = px.histogram(
        df,
        x="tenure",
        color="Churn",
        nbins=24,
        barmode="overlay",
        opacity=0.75,
        color_discrete_map={"No": COLORS["blue"], "Yes": COLORS["danger"]},
        labels={"tenure": "Tenure (Months)"},
    )
    return _apply_clean_layout(fig, "Customer Tenure Distribution by Churn")


def plot_confusion_matrix(cm: List[List[int]], model_name: str) -> go.Figure:
    """Heatmap for a 2x2 confusion matrix."""
    labels = ["Retained (No)", "Churned (Yes)"]
    fig = px.imshow(
        cm,
        text_auto=True,
        x=labels,
        y=labels,
        color_continuous_scale=["#F1F5F9", COLORS["teal"], COLORS["navy"]],
        labels=dict(x="Predicted Label", y="Actual Label", color="Count"),
    )
    fig.update_layout(coloraxis_showscale=False)
    return _apply_clean_layout(fig, f"Confusion Matrix — {model_name}", height=360)


def plot_roc_curves(models_dict: Dict[str, Dict[str, Any]]) -> go.Figure:
    """Overlay ROC curves for all evaluated models."""
    palette = [COLORS["teal"], COLORS["blue"], COLORS["warning"], COLORS["danger"]]
    fig = go.Figure()

    for idx, (name, metrics) in enumerate(models_dict.items()):
        roc = metrics["roc_curve"]
        auc_val = metrics["roc_auc"]
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"{name} (AUC = {auc_val:.3f})",
                line=dict(width=2.5, color=palette[idx % len(palette)]),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash", color=COLORS["slate"], width=1.5),
        )
    )
    fig.update_xaxes(title_text="False Positive Rate")
    fig.update_yaxes(title_text="True Positive Rate")
    return _apply_clean_layout(fig, "ROC Curves — Model Comparison", height=420)
