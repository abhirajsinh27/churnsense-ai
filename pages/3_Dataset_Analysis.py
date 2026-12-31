"""Dataset Analysis — General-Purpose CSV Exploratory Data Analysis."""

import pandas as pd
import plotly.express as px
import streamlit as st

from components.sidebar import render_sidebar
from utils.config import COLORS
from utils.helpers import apply_custom_css

st.set_page_config(page_title="Dataset Analysis | ChurnSense AI", page_icon="🔍", layout="wide")
apply_custom_css()
render_sidebar()

st.title("Dataset Analysis (General CSV Explorer)")
st.markdown(
    '<p class="page-subtitle">Upload any CSV dataset for automated exploratory data analysis, independent of the IBM Telco model.</p>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is None:
    st.info("Upload any `.csv` file above to inspect its structure, missing values, summaries, and interactive charts.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read CSV file: {exc}")
    st.stop()

if df.empty:
    st.warning("The uploaded CSV file contains no rows.")
    st.stop()

# Top summary KPIs
num_rows, num_cols = df.shape
total_missing = int(df.isna().sum().sum())
duplicate_rows = int(df.duplicated().sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Rows", f"{num_rows:,}")
k2.metric("Columns", f"{num_cols:,}")
k3.metric("Missing Cells", f"{total_missing:,}")
k4.metric("Duplicate Rows", f"{duplicate_rows:,}")

st.markdown("### Dataset Preview")
st.dataframe(df.head(50), width="stretch")

# Schema & Missing Values Report
st.markdown("### Data Types & Missing Values")
schema_df = pd.DataFrame(
    {
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Non-Null Count": df.notna().sum().values,
        "Missing Count": df.isna().sum().values,
        "Missing (%)": (df.isna().mean() * 100).round(2).values,
        "Unique Values": df.nunique().values,
    }
)
st.dataframe(schema_df, width="stretch")

# Numerical & Categorical Summaries
numeric_cols = df.select_dtypes(include="number").columns.tolist()
categorical_cols = df.select_dtypes(exclude="number").columns.tolist()

sum_tab1, sum_tab2 = st.tabs(["Numerical Summary", "Categorical Summary"])
with sum_tab1:
    if numeric_cols:
        st.dataframe(df[numeric_cols].describe().T, width="stretch")
    else:
        st.info("No numerical columns detected in this dataset.")

with sum_tab2:
    if categorical_cols:
        st.dataframe(df[categorical_cols].astype(str).describe().T, width="stretch")
    else:
        st.info("No categorical columns detected in this dataset.")

# Interactive Visualizations
st.markdown("### Interactive Visualizations")
viz_col1, viz_col2 = st.columns(2)

with viz_col1:
    if numeric_cols:
        selected_num = st.selectbox("Select numerical column for distribution", numeric_cols)
        fig_hist = px.histogram(
            df,
            x=selected_num,
            nbins=30,
            color_discrete_sequence=[COLORS["teal"]],
            title=f"Distribution of {selected_num}",
        )
        fig_hist.update_layout(paper_bgcolor=COLORS["card_bg"], plot_bgcolor=COLORS["card_bg"])
        st.plotly_chart(fig_hist, width="stretch")
    else:
        st.info("Upload a dataset with numeric columns to plot distributions.")

with viz_col2:
    if categorical_cols:
        selected_cat = st.selectbox("Select categorical column for frequency", categorical_cols)
        top_counts = df[selected_cat].astype(str).value_counts().head(15).reset_index()
        top_counts.columns = [selected_cat, "Count"]
        fig_bar = px.bar(
            top_counts,
            x=selected_cat,
            y="Count",
            color_discrete_sequence=[COLORS["blue"]],
            title=f"Top Categories in {selected_cat}",
        )
        fig_bar.update_layout(paper_bgcolor=COLORS["card_bg"], plot_bgcolor=COLORS["card_bg"])
        st.plotly_chart(fig_bar, width="stretch")
    else:
        st.info("Upload a dataset with categorical columns to plot category counts.")

if len(numeric_cols) >= 2:
    st.markdown("### Correlation Heatmap (Numerical Features)")
    corr = df[numeric_cols].corr(numeric_only=True).round(2)
    fig_corr = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Feature Correlation Matrix",
    )
    fig_corr.update_layout(paper_bgcolor=COLORS["card_bg"], height=460)
    st.plotly_chart(fig_corr, width="stretch")
