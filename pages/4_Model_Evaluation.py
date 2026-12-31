"""Model Evaluation — Compare 4 ML Models, Metrics, Confusion Matrix, and ROC Curves."""

import json
import pandas as pd
import streamlit as st

from components.charts import plot_confusion_matrix, plot_roc_curves
from components.sidebar import render_sidebar
from utils.config import EVALUATION_PATH
from utils.helpers import apply_custom_css

st.set_page_config(page_title="Model Evaluation | ChurnSense AI", page_icon="📈", layout="wide")
apply_custom_css()
render_sidebar()

st.title("Model Evaluation & Comparison")
st.markdown(
    '<p class="page-subtitle">Performance comparison across Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting.</p>',
    unsafe_allow_html=True,
)

if not EVALUATION_PATH.exists():
    st.error(
        f"Evaluation file not found at '{EVALUATION_PATH}'. "
        "Run `python -m ml.train` to train models and generate evaluation metrics."
    )
    st.stop()

with open(EVALUATION_PATH, "r", encoding="utf-8") as file:
    eval_data = json.load(file)

selected_model = eval_data["selected_model"]
selection_criteria = eval_data["selection_criteria"]
dataset_summary = eval_data["dataset_summary"]
models_dict = eval_data["models"]

# Selected Model Banner
st.markdown(
    f"""
    <div class="churn-card">
        <h4 style="margin-top:0;">Selected Production Model: {selected_model}</h4>
        <p style="margin-bottom:4px;"><strong>Selection Rationale:</strong> {selection_criteria}</p>
        <p style="margin-bottom:0;">
            <strong>Dataset Split:</strong> {dataset_summary['total_rows']:,} cleaned rows
            ({dataset_summary['train_rows']:,} train / {dataset_summary['test_rows']:,} test,
            churn rate {dataset_summary['churn_rate_percent']}%)
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Comparison Table
rows = []
for model_name, metrics in models_dict.items():
    rows.append(
        {
            "Model": model_name,
            "Accuracy": metrics["accuracy"],
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1-Score": metrics["f1_score"],
            "ROC-AUC": metrics["roc_auc"],
            "CV ROC-AUC (5-Fold)": metrics["cv_roc_auc_mean"],
            "Selected": "Yes" if model_name == selected_model else "No",
        }
    )

comparison_df = pd.DataFrame(rows).sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)

st.markdown("### Model Comparison Table")
st.dataframe(
    comparison_df.style.format(
        {
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}",
            "ROC-AUC": "{:.4f}",
            "CV ROC-AUC (5-Fold)": "{:.4f}",
        }
    ),
    width="stretch",
)

# Charts: ROC Curve + Confusion Matrix
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.plotly_chart(plot_roc_curves(models_dict), width="stretch")

with chart_col2:
    model_names = list(models_dict.keys())
    default_idx = model_names.index(selected_model) if selected_model in model_names else 0
    chosen_cm_model = st.selectbox("Inspect Confusion Matrix for Model:", model_names, index=default_idx)
    cm = models_dict[chosen_cm_model]["confusion_matrix"]
    st.plotly_chart(plot_confusion_matrix(cm, chosen_cm_model), width="stretch")
