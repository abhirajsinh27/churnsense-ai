"""Batch Prediction — Score IBM Telco-Compatible CSV Files."""

import pandas as pd
import streamlit as st

from components.metrics import render_batch_kpis
from components.sidebar import render_sidebar
from ml.predict import load_trained_model, predict_batch_customers
from utils.config import FEATURE_COLUMNS
from utils.helpers import apply_custom_css

st.set_page_config(page_title="Batch Prediction | ChurnSense AI", page_icon="📁", layout="wide")
apply_custom_css()
render_sidebar()

st.title("Batch Customer Churn Prediction")
st.markdown(
    '<p class="page-subtitle">Upload an IBM Telco-compatible CSV file to score multiple customers and export predictions.</p>',
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_model():
    """Load the trained Scikit-learn pipeline once per session."""
    return load_trained_model()


try:
    model_pipeline = get_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

with st.expander("Required IBM Telco Input Columns"):
    st.write(", ".join(FEATURE_COLUMNS))
    st.caption("Optional columns such as `customerID` are preserved in the output, and `Churn` is ignored during prediction.")

uploaded_file = st.file_uploader("Upload IBM Telco-compatible CSV", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file containing customer records matching the IBM Telco schema.")
    st.stop()

try:
    input_df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read uploaded CSV: {exc}")
    st.stop()

try:
    results_df = predict_batch_customers(input_df, model_pipeline=model_pipeline)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:
    st.error(f"Batch prediction failed: {exc}")
    st.stop()

render_batch_kpis(results_df)
st.markdown("### Prediction Results")
st.dataframe(results_df, width="stretch")

csv_bytes = results_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Predictions as CSV",
    data=csv_bytes,
    file_name="churnsense_batch_predictions.csv",
    mime="text/csv",
    type="primary",
)
