"""Overview Dashboard — Business KPIs, Churn Drivers, and Key Insights."""

import streamlit as st

from components.charts import (
    plot_churn_distribution,
    plot_contract_churn,
    plot_monthly_charges_by_churn,
    plot_tenure_distribution,
)
from components.metrics import render_overview_kpis
from components.sidebar import render_sidebar
from utils.helpers import apply_custom_css, load_telco_dataset

st.set_page_config(page_title="Overview | ChurnSense AI", page_icon="📊", layout="wide")
apply_custom_css()
render_sidebar()

st.title("Overview Dashboard")
st.markdown(
    '<p class="page-subtitle">Executive summary of customer retention, churn drivers, and revenue exposure.</p>',
    unsafe_allow_html=True,
)

try:
    df = load_telco_dataset()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

render_overview_kpis(df)
st.markdown("")

# Row 1: Churn distribution & Contract type
row1_col1, row1_col2 = st.columns(2)
with row1_col1:
    st.plotly_chart(plot_churn_distribution(df), width="stretch")
with row1_col2:
    st.plotly_chart(plot_contract_churn(df), width="stretch")

# Row 2: Monthly charges & Tenure
row2_col1, row2_col2 = st.columns(2)
with row2_col1:
    st.plotly_chart(plot_monthly_charges_by_churn(df), width="stretch")
with row2_col2:
    st.plotly_chart(plot_tenure_distribution(df), width="stretch")

# Business Insights derived directly from the dataset
month_to_month_churn = (
    df.loc[df["Contract"] == "Month-to-month", "Churn"].eq("Yes").mean() * 100
)
two_year_churn = (
    df.loc[df["Contract"] == "Two year", "Churn"].eq("Yes").mean() * 100
)
avg_churned_charge = df.loc[df["Churn"] == "Yes", "MonthlyCharges"].mean()
avg_retained_charge = df.loc[df["Churn"] == "No", "MonthlyCharges"].mean()
median_churned_tenure = df.loc[df["Churn"] == "Yes", "tenure"].median()

st.markdown("### Key Business Insights")
st.markdown(
    f"""
    <div class="churn-card">
        <ul style="margin-bottom:0;">
            <li><strong>Contract Commitment Matters:</strong> Month-to-month customers churn at
                <strong>{month_to_month_churn:.1f}%</strong>, compared to just
                <strong>{two_year_churn:.1f}%</strong> for two-year contracts.</li>
            <li><strong>Higher Monthly Bills Drive Risk:</strong> Churned customers pay an average of
                <strong>${avg_churned_charge:.2f}/month</strong> versus
                <strong>${avg_retained_charge:.2f}/month</strong> for retained customers.</li>
            <li><strong>Early-Tenure Vulnerability:</strong> Half of all churned customers leave within their
                first <strong>{median_churned_tenure:.0f} months</strong>, highlighting the importance of early onboarding.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)
