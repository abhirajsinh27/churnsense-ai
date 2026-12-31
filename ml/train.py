"""Train and compare 4 ML models on the IBM Telco Customer Churn dataset."""

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ml.evaluate import evaluate_classifier
from ml.preprocessing import (
    build_preprocessor,
    clean_telco_dataframe,
    split_features_and_target,
)
from utils.config import ARTIFACTS_DIR, DATASET_PATH, EVALUATION_PATH, MODEL_PATH


def get_candidate_models() -> Dict[str, Any]:
    """Return the four candidate classification models for comparison."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=10, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }


def select_best_model(results: Dict[str, Dict[str, Any]]) -> str:
    """Select the best model using a balanced score (ROC-AUC + F1-score)."""
    return max(
        results.keys(),
        key=lambda name: (results[name]["roc_auc"], results[name]["f1_score"]),
    )


def train_and_save_models(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
    evaluation_path: Path = EVALUATION_PATH,
) -> Dict[str, Any]:
    """Run the full training, cross-validation, evaluation, and artifact-saving workflow."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{dataset_path}'. "
            "Run `python ml/download_data.py` first."
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from: {dataset_path}")
    raw_df = pd.read_csv(dataset_path)
    cleaned_df = clean_telco_dataframe(raw_df, is_training=True)
    X_train, X_test, y_train, y_test = split_features_and_target(cleaned_df)

    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidate_models = get_candidate_models()

    trained_pipelines: Dict[str, Pipeline] = {}
    evaluation_results: Dict[str, Dict[str, Any]] = {}

    for model_name, estimator in candidate_models.items():
        print(f"Training {model_name}...")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        pipeline.fit(X_train, y_train)

        metrics = evaluate_classifier(pipeline, X_test, y_test)
        metrics["cv_roc_auc_mean"] = round(float(cv_scores.mean()), 4)
        metrics["cv_roc_auc_std"] = round(float(cv_scores.std()), 4)

        trained_pipelines[model_name] = pipeline
        evaluation_results[model_name] = metrics

        print(
            f"  -> ROC-AUC: {metrics['roc_auc']:.4f} | "
            f"F1: {metrics['f1_score']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"Accuracy: {metrics['accuracy']:.4f}"
        )

    best_model_name = select_best_model(evaluation_results)
    best_pipeline = trained_pipelines[best_model_name]

    joblib.dump(best_pipeline, model_path)
    print(f"\nSelected best model: {best_model_name}")
    print(f"Saved model pipeline to: {model_path}")

    summary = {
        "selected_model": best_model_name,
        "selection_criteria": (
            "Selected based on highest test ROC-AUC (with F1-score as tie-breaker) "
            "to balance churn detection recall and precision on imbalanced data."
        ),
        "dataset_summary": {
            "total_rows": int(len(cleaned_df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "churn_rate_percent": round(float((cleaned_df["Churn"] == "Yes").mean() * 100), 2),
        },
        "models": evaluation_results,
    }

    with open(evaluation_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"Saved evaluation report to: {evaluation_path}")

    return summary


if __name__ == "__main__":
    train_and_save_models()
