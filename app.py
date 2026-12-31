"""ChurnSense AI — Main Streamlit Application Entry Point."""

import streamlit as st

from components.sidebar import render_sidebar
from utils.helpers import apply_custom_css

st.set_page_config(
    page_title="ChurnSense AI — Customer Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()
render_sidebar()

st.title("ChurnSense AI")
st.markdown(
    '<p class="page-subtitle">'
    "End-to-End Customer Churn Prediction & Business Analytics Platform"
    "</p>",
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="churn-card">
        <h3 style="margin-top:0;">Welcome to ChurnSense AI</h3>
        <p style="margin-bottom:0;">
            ChurnSense AI helps subscription and telecom teams identify customers at risk of
            leaving, explore churn drivers, compare Machine Learning models, and score new
            customer cohorts in seconds. Use the sidebar navigation to explore each module.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
        <div class="churn-card">
            <h4>1. Overview Dashboard</h4>
            <p>Explore key churn KPIs, contract breakdowns, monthly charges, tenure patterns, and business insights.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="churn-card">
            <h4>4. Model Evaluation</h4>
            <p>Compare Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting with ROC curves & confusion matrices.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="churn-card">
            <h4>2. Customer Prediction</h4>
            <p>Score an individual customer profile using the trained Scikit-learn pipeline and view risk level & probability.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="churn-card">
            <h4>5. Batch Prediction</h4>
            <p>Upload an IBM Telco-compatible CSV to generate churn predictions, risk categories, and a downloadable report.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        """
        <div class="churn-card">
            <h4>3. Dataset Analysis</h4>
            <p>Upload any CSV dataset for instant automated EDA: missing values, duplicates, summary statistics, and interactive charts.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="churn-card">
            <h4>Tech Stack</h4>
            <p>Built with Python, Pandas, Scikit-learn, Plotly, and Streamlit using a reproducible preprocessing & modeling pipeline.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
