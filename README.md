# ChurnSense AI — Customer Churn Prediction & Analytics Platform

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)

**ChurnSense AI** is an end-to-end Machine Learning and Business Analytics application built on the **IBM Telco Customer Churn** dataset. It combines a leak-free Scikit-learn training pipeline with a multi-page Streamlit dashboard for executive churn analytics, individual customer risk scoring, batch CSV predictions, and general-purpose CSV exploratory data analysis.

---

## Key Features

- **Overview Dashboard (`1_Overview.py`):** Executive KPIs (total customers, churned customers, churn rate, retained customers), contract-type churn breakdown, monthly charges vs. churn, tenure distribution, and data-driven business insights.
- **Individual Customer Prediction (`2_Customer_Prediction.py`):** Interactive form using the IBM Telco schema to predict churn (`Yes` / `No`), churn probability, and risk tier (`Low`, `Medium`, `High`) using the saved Scikit-learn pipeline.
- **Dataset Analysis (`3_Dataset_Analysis.py`):** General-purpose CSV explorer—upload **any** CSV file to inspect shape, missing values, duplicate rows, data types, numerical/categorical summaries, distributions, and correlation heatmaps.
- **Model Evaluation (`4_Model_Evaluation.py`):** Side-by-side comparison of 4 classifiers across Accuracy, Precision, Recall, F1-score, ROC-AUC, 5-fold CV ROC-AUC, overlaid ROC curves, and interactive Confusion Matrices.
- **Batch Prediction (`5_Batch_Prediction.py`):** Upload an IBM Telco-compatible CSV to score multiple customers at once, validate required columns, view summary KPIs, and download predictions as a CSV.

---

## Machine Learning Workflow & Results

### Preprocessing & Pipeline Design
- **Data Cleaning:** Strips whitespace, converts `TotalCharges` to numeric, removes duplicate records, and excludes `customerID` from model features.
- **No Data Leakage:** Uses a stratified 80/20 train/test split (`7,021` cleaned rows -> `5,616` train / `1,405` test, `26.45%` churn rate).
- **Scikit-learn Pipeline (`ColumnTransformer`):**
  - **Numerical features** (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`): `SimpleImputer(strategy="median")` + `StandardScaler()`
  - **Categorical features** (15 service, contract, and demographic fields): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`

### Model Comparison (Test Set + 5-Fold Stratified CV)

| Model | Accuracy | Precision | Recall | F1-Score | Test ROC-AUC | 5-Fold CV ROC-AUC | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting** | 0.8021 | 0.6655 | 0.5081 | 0.5762 | **0.8406** | **0.8493** | **Yes** |
| **Logistic Regression** | 0.8028 | 0.6610 | 0.5242 | 0.5847 | 0.8403 | 0.8458 | No |
| **Random Forest** | 0.7986 | 0.6606 | 0.4919 | 0.5639 | 0.8395 | 0.8464 | No |
| **Decision Tree** | 0.7964 | 0.6453 | 0.5134 | 0.5719 | 0.8292 | 0.8182 | No |

> **Selection Rationale:** **Gradient Boosting** was selected based on the highest test ROC-AUC (`0.8406`) and 5-fold CV ROC-AUC (`0.8493`), balancing precision and recall on an imbalanced churn dataset (`26.45%` positive class).

---

## Technology Stack

- **Language & Data:** Python, Pandas, NumPy
- **Machine Learning:** Scikit-learn, Joblib
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Web App:** Streamlit
- **Notebook & Testing:** Jupyter Notebook, Pytest

---

## Project Structure

```text
churnsense-ai/
├── app.py                              # Main Streamlit entry point
├── pages/
│   ├── 1_Overview.py                   # Executive churn KPIs & drivers
│   ├── 2_Customer_Prediction.py        # Single-customer prediction form
│   ├── 3_Dataset_Analysis.py           # General CSV EDA explorer
│   ├── 4_Model_Evaluation.py           # 4-model comparison & ROC/CM charts
│   └── 5_Batch_Prediction.py           # Schema-validated batch CSV scoring
├── components/
│   ├── sidebar.py                      # Branded sidebar & model status
│   ├── metrics.py                      # Reusable KPI cards
│   └── charts.py                       # Plotly chart builders
├── ml/
│   ├── data/
│   │   └── Telco-Customer-Churn.csv    # IBM Telco dataset
│   ├── notebooks/
│   │   └── 01_data_understanding_eda.ipynb
│   ├── preprocessing.py                # Cleaning, splitting & ColumnTransformer
│   ├── train.py                        # 4-model training & artifact export
│   ├── evaluate.py                     # Classification & ROC metrics
│   ├── predict.py                      # Single & batch inference helpers
│   └── download_data.py                # Dataset download script
├── artifacts/
│   ├── churn_model.joblib              # Saved best Scikit-learn pipeline
│   └── model_evaluation.json           # Saved metrics & ROC curve data
├── utils/
│   ├── config.py                       # Paths, schema & theme palette
│   └── helpers.py                      # CSS styling, risk mapping & data loader
├── tests/
│   └── test_preprocessing.py           # Preprocessing & schema validation tests
├── .streamlit/
│   └── config.toml                     # Light SaaS theme configuration
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting Started (Windows PowerShell)

### 1. Clone the Repository
```powershell
git clone https://github.com/<your-username>/churnsense-ai.git
cd churnsense-ai
```

### 2. Create & Activate a Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 4. Launch the Streamlit App
The pre-trained model (`artifacts/churn_model.joblib`) and dataset (`ml/data/Telco-Customer-Churn.csv`) are included, so you can launch immediately:
```powershell
streamlit run app.py
```

---

## Optional: Retrain Models, Download Data, or Run Tests

- **Download dataset** (if missing):
  ```powershell
  python -m ml.download_data
  ```
- **Retrain all 4 models & regenerate `artifacts/`:**
  ```powershell
  python -m ml.train
  ```
- **Run unit tests:**
  ```powershell
  pytest -v
  ```

---

## Deploying to Streamlit Community Cloud

1. Ensure `artifacts/churn_model.joblib`, `artifacts/model_evaluation.json`, and `ml/data/Telco-Customer-Churn.csv` are committed to your GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **New app**, choose your repository and `main` branch, and set **Main file path** to `app.py`.
4. Click **Deploy**.
