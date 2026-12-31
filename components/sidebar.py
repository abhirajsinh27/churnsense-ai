"""Shared sidebar component for ChurnSense AI."""

import streamlit as st
from utils.config import MODEL_PATH


def render_sidebar() -> None:
    """Render the branded navigation sidebar and model status indicator."""
    with st.sidebar:
        st.markdown("## ChurnSense AI")
        st.caption("Customer Churn Prediction & Analytics")
        st.markdown("---")

        st.markdown("### Platform Status")
        if MODEL_PATH.exists():
            st.success("Trained Model: Ready")
        else:
            st.warning("Model Not Trained")
            st.caption("Run `python -m ml.train` to generate the model.")

        st.markdown("---")
        st.markdown(
            "**Dataset:** IBM Telco Customer Churn  \n"
            "**Target:** `Churn` (Yes / No)  \n"
            "**Pipeline:** Scikit-learn + Joblib"
        )
