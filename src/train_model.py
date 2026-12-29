import os
import json
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from data_preprocessing import load_and_clean_data, split_data, get_preprocessor


def build_models():
    """Return a dictionary of scikit-learn Pipelines with balanced class weights."""
    models = {
        "Logistic Regression": Pipeline(steps=[
            ("preprocessor", get_preprocessor()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42
            ))
        ]),
        "Decision Tree": Pipeline(steps=[
            ("preprocessor", get_preprocessor()),
            ("classifier", DecisionTreeClassifier(
                class_weight="balanced",
                max_depth=8,
                random_state=42
            ))
        ]),
        "Random Forest": Pipeline(steps=[
            ("preprocessor", get_preprocessor()),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                max_depth=12,
                n_jobs=-1,          # Use all CPU cores for faster training
                random_state=42
            ))
        ]),
    }
    return models


def train_and_select_best():
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs/model_metrics", exist_ok=True)

    print("1. Loading and splitting data...")
    df = load_and_clean_data()
    X_train, X_test, y_train, y_test = split_data(df)

    models = build_models()
    results = []
    best_model_name = None
    best_pipeline = None
    best_pr_auc = -1.0

    print("\n2. Training and evaluating models...")
    for name, pipeline in models.items():
        print(f"   -> Training {name}...")
        pipeline.fit(X_train, y_train)

        # Predictions & probabilities on unseen test set
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "Model": name,
            "Precision": round(float(precision_score(y_test, y_pred)), 4),
            "Recall": round(float(recall_score(y_test, y_pred)), 4),
            "F1-Score": round(float(f1_score(y_test, y_pred)), 4),
            "ROC-AUC": round(float(roc_auc_score(y_test, y_proba)), 4),
            "PR-AUC": round(float(average_precision_score(y_test, y_proba)), 4),
        }
        results.append(metrics)

        print(f"      Precision: {metrics['Precision']} | Recall: {metrics['Recall']} | "
              f"F1: {metrics['F1-Score']} | PR-AUC: {metrics['PR-AUC']}")

        # Select best model based on Precision-Recall AUC (best metric for imbalanced fraud)
        if metrics["PR-AUC"] > best_pr_auc:
            best_pr_auc = metrics["PR-AUC"]
            best_model_name = name
            best_pipeline = pipeline

    # Save comparison metrics
    results_df = pd.DataFrame(results).sort_values(by="PR-AUC", ascending=False)
    results_df.to_csv("outputs/model_metrics/model_comparison.csv", index=False)

    # Save all trained models individually for Phase 5 evaluation curves
    for name, pipeline in models.items():
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(pipeline, f"models/{safe_name}.pkl")

    # Save the best model pipeline as best_model.pkl
    joblib.dump(best_pipeline, "models/best_model.pkl")

    summary = {
        "best_model": best_model_name,
        "best_pr_auc": best_pr_auc,
        "feature_columns": list(X_train.columns),
    }
    with open("outputs/model_metrics/best_model_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\n--- Model Comparison (Sorted by PR-AUC) ---")
    print(results_df.to_string(index=False))
    print(f"\nBest Model Saved: {best_model_name} (PR-AUC = {best_pr_auc})")
    print("Saved to: models/best_model.pkl")


if __name__ == "__main__":
    train_and_select_best()