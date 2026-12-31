"""Customer Prediction — Individual Churn Scoring Form."""

import streamlit as st

from components.sidebar import render_sidebar
from ml.predict import load_trained_model, predict_single_customer
from utils.config import FEATURE_OPTIONS
from utils.helpers import apply_custom_css, format_risk_badge

st.set_page_config(page_title="Customer Prediction | ChurnSense AI", page_icon="🎯", layout="wide")
apply_custom_css()
render_sidebar()

st.title("Individual Customer Churn Prediction")
st.markdown(
    '<p class="page-subtitle">Enter an IBM Telco customer profile to predict churn probability and risk category.</p>',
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

with st.form("customer_prediction_form"):
    st.subheader("Customer Profile & Account Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Demographics**")
        gender = st.selectbox("Gender", FEATURE_OPTIONS["gender"])
        senior_label = st.selectbox("Senior Citizen", ["No", "Yes"])
        senior_citizen = 1 if senior_label == "Yes" else 0
        partner = st.selectbox("Partner", FEATURE_OPTIONS["Partner"])
        dependents = st.selectbox("Dependents", FEATURE_OPTIONS["Dependents"])
        tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=12, step=1)

    with col2:
        st.markdown("**Services Subscribed**")
        phone_service = st.selectbox("Phone Service", FEATURE_OPTIONS["PhoneService"])
        multiple_lines = st.selectbox("Multiple Lines", FEATURE_OPTIONS["MultipleLines"])
        internet_service = st.selectbox("Internet Service", FEATURE_OPTIONS["InternetService"])
        online_security = st.selectbox("Online Security", FEATURE_OPTIONS["OnlineSecurity"])
        online_backup = st.selectbox("Online Backup", FEATURE_OPTIONS["OnlineBackup"])
        device_protection = st.selectbox("Device Protection", FEATURE_OPTIONS["DeviceProtection"])

    with col3:
        st.markdown("**Streaming & Billing**")
        tech_support = st.selectbox("Tech Support", FEATURE_OPTIONS["TechSupport"])
        streaming_tv = st.selectbox("Streaming TV", FEATURE_OPTIONS["StreamingTV"])
        streaming_movies = st.selectbox("Streaming Movies", FEATURE_OPTIONS["StreamingMovies"])
        contract = st.selectbox("Contract", FEATURE_OPTIONS["Contract"])
        paperless_billing = st.selectbox("Paperless Billing", FEATURE_OPTIONS["PaperlessBilling"])
        payment_method = st.selectbox("Payment Method", FEATURE_OPTIONS["PaymentMethod"])

    charge_col1, charge_col2 = st.columns(2)
    with charge_col1:
        monthly_charges = st.number_input(
            "Monthly Charges ($)", min_value=0.0, max_value=500.0, value=70.0, step=1.0
        )
    with charge_col2:
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=20000.0,
            value=float(tenure * monthly_charges),
            step=10.0,
        )

    submitted = st.form_submit_button("Predict Customer Churn", type="primary", width="stretch")

if submitted:
    customer_payload = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    try:
        result = predict_single_customer(customer_payload, model_pipeline=model_pipeline)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    pred_label = result["prediction"]
    prob_pct = result["probability"] * 100
    risk = result["risk_category"]
    badge_html = format_risk_badge(risk)

    st.markdown("### Prediction Result")
    res_col1, res_col2, res_col3 = st.columns(3)
    res_col1.metric("Churn Prediction", pred_label)
    res_col2.metric("Churn Probability", f"{prob_pct:.1f}%")
    res_col3.metric("Risk Category", risk)

    st.markdown(
        f"""
        <div class="churn-card">
            <h4 style="margin-top:0;">Assessment Summary &nbsp; {badge_html}</h4>
            <p style="margin-bottom:0;">
                The model predicts <strong>Churn = {pred_label}</strong> with an estimated
                probability of <strong>{prob_pct:.1f}%</strong>.
                {"Consider proactive retention outreach (e.g., contract upgrade or loyalty discount)."
                 if risk in ("Medium", "High")
                 else "Customer shows healthy retention signals."}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
