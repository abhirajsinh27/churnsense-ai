# ChurnSense AI — Customer Churn Prediction & Analytics Platform

ChurnSense AI is an end-to-end Machine Learning and Business Analytics application built with Python, Scikit-learn, Plotly, and Streamlit. It predicts customer churn on the **IBM Telco Customer Churn** dataset, compares four classification algorithms, and provides interactive dashboards for executive reporting, individual scoring, batch scoring, and general CSV exploration.

---

## 1. Project Overview

Customer retention is critical for subscription businesses. ChurnSense AI demonstrates a complete, leak-free Machine Learning workflow:
- Data cleaning and type conversion (`TotalCharges` to numeric, duplicate removal, `customerID` exclusion).
- Preprocessing inside a Scikit-learn `Pipeline` with `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`).
- Stratified train/test splitting and 5-fold cross-validation.
- Training and comparing four models: **Logistic Regression**, **Decision Tree**, **Random Forest**, and **Gradient Boosting**.
- Interactive multi-page Streamlit dashboard for business users and data teams.

---

## 2. Features

- **Overview Dashboard:** Executive KPIs (total customers, churned customers, churn rate, retained customers), contract churn breakdown, monthly charges vs. churn, tenure distribution, and automated business insights.
- **Individual Customer Prediction:** Interactive form using IBM Telco features to predict churn (`Yes`/`No`), churn probability, and risk category (`Low`, `Medium`, `High`).
- **Dataset Analysis (General CSV Explorer):** Upload *any* CSV file for instant EDA—preview, shape, missing values report, duplicate count, data types, numerical/categorical summaries, and interactive Plotly charts.
- **Model Evaluation:** Side-by-side comparison table (Accuracy, Precision, Recall, F1-score, ROC-AUC, 5-fold CV ROC-AUC), overlaid ROC curves, and per-model Confusion Matrix.
- **Batch Prediction:** Upload an IBM Telco-compatible CSV to score all rows, validate schema, view summary KPIs, and download results as a CSV.

---

## 3. Technology Stack

- **Programming & ML:** Python, Pandas, NumPy, Scikit-learn, Joblib
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Development & Testing:** Jupyter Notebook, Pytest, Git & GitHub

---

## 4. Folder Structure

```text
churnsense-ai/
├── app.py
├── pages/
│   ├── 1_Overview.py
│   ├── 2_Customer_Prediction.py
│   ├── 3_Dataset_Analysis.py
│   ├── 4_Model_Evaluation.py
│   └── 5_Batch_Prediction.py
├── components/
│   ├── sidebar.py
│   ├── metrics.py
│   └── charts.py
├── ml/
│   ├── data/
│   │   └── Telco-Customer-Churn.csv
│   ├── notebooks/
│   │   └── 01_data_understanding_eda.ipynb
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── download_data.py
├── artifacts/
│   ├── churn_model.joblib
│   └── model_evaluation.json
├── utils/
│   ├── config.py
│   └── helpers.py
├── tests/
│   └── test_preprocessing.py
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 5. Dataset Download

The project uses the **IBM Telco Customer Churn** dataset (`Telco-Customer-Churn.csv`).  
If `ml/data/Telco-Customer-Churn.csv` is not already present, download it by running:

```powershell
python -m ml.download_data
```

If automatic download is blocked, download the CSV manually from IBM's GitHub repository and save it to `ml/data/Telco-Customer-Churn.csv`.

---

## 6. Virtual Environment Setup (Windows PowerShell)

```powershell
cd churnsense-ai
python -m venv venv
.\venv\Scripts\Activate.ps1
```

---

## 7. Dependency Installation

```powershell
pip install -r requirements.txt
```

---

## 8. Model Training Command

Train all four models, compare metrics, and save the best pipeline + evaluation report into `artifacts/`:

```powershell
python -m ml.train
```

Run the unit tests to verify preprocessing and schema validation:

```powershell
pytest
```

---

## 9. How to Launch Streamlit

```powershell
streamlit run app.py
```

Open the local URL shown in your terminal (typically `http://localhost:8501`).

---

## 10. How to Use Each Dashboard Page

1. **Overview (`1_Overview.py`):** View overall churn KPIs, contract risk, pricing impact, and tenure trends on the IBM Telco dataset.
2. **Customer Prediction (`2_Customer_Prediction.py`):** Fill in customer demographics, services, and billing details, then click **Predict Customer Churn** to get a Yes/No prediction, probability, and risk badge.
3. **Dataset Analysis (`3_Dataset_Analysis.py`):** Upload any CSV file to inspect missing values, duplicates, summary statistics, distributions, and correlations.
4. **Model Evaluation (`4_Model_Evaluation.py`):** Review the 4-model comparison table, ROC curves, confusion matrices, and the rationale for the selected model.
5. **Batch Prediction (`5_Batch_Prediction.py`):** Upload an IBM Telco-compatible CSV file, inspect the scored results, and click **Download Predictions as CSV**.

---

## 11. GitHub Upload Instructions

> **Important:** Make sure `artifacts/churn_model.joblib` and `artifacts/model_evaluation.json` are committed to GitHub so Streamlit Community Cloud can run predictions immediately without retraining.

```powershell
git init
git add .
git commit -m "Initial commit: ChurnSense AI platform"
git branch -M main
git remote add origin https://github.com/<your-username>/churnsense-ai.git
git push -u origin main
```

---

## 12. Streamlit Community Cloud Deployment

1. Push your repository (including `artifacts/` and `ml/data/Telco-Customer-Churn.csv`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository and branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy**.
