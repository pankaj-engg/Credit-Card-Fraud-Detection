import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

from data_preprocessing import load_and_clean_data, split_data

sns.set_theme(style="whitegrid")


def evaluate_all_models():
    os.makedirs("outputs/charts", exist_ok=True)

    df = load_and_clean_data()
    _, X_test, _, y_test = split_data(df)

    model_files = {
        "Logistic Regression": "models/logistic_regression.pkl",
        "Decision Tree": "models/decision_tree.pkl",
        "Random Forest": "models/random_forest.pkl",
    }

    loaded_models = {name: joblib.load(path) for name, path in model_files.items()}

    # 1. Confusion Matrices (Side-by-side)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (name, model) in zip(axes, loaded_models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Legit (0)", "Fraud (1)"],
            yticklabels=["Legit (0)", "Fraud (1)"],
            ax=ax
        )
        ax.set_title(f"{name}\nConfusion Matrix", fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.tight_layout()
    plt.savefig("outputs/charts/04_confusion_matrices.png", dpi=150)
    plt.close()

    # 2. ROC Curves
    plt.figure(figsize=(8, 5.5))
    for name, model in loaded_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (ROC-AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1, label="Random Guess")
    plt.title("ROC Curves — Model Comparison", fontweight="bold")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("outputs/charts/05_roc_curves.png", dpi=150)
    plt.close()

    # 3. Precision-Recall Curves
    plt.figure(figsize=(8, 5.5))
    for name, model in loaded_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        plt.plot(recall, precision, lw=2, label=f"{name} (PR-AUC = {pr_auc:.4f})")

    baseline = y_test.mean()
    plt.axhline(y=baseline, color="gray", linestyle="--", lw=1,
                label=f"No-Skill Baseline ({baseline:.4f})")
    plt.title("Precision-Recall Curves — Model Comparison", fontweight="bold")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig("outputs/charts/06_precision_recall_curves.png", dpi=150)
    plt.close()

    # 4. Feature Importance (from winning Random Forest pipeline)
    rf_pipeline = loaded_models["Random Forest"]
    rf_clf = rf_pipeline.named_steps["classifier"]

    # ColumnTransformer puts ["Time", "Amount"] first, then remainder V1-V28
    feature_names = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    importances = pd.Series(rf_clf.feature_importances_, index=feature_names)
    top_features = importances.sort_values(ascending=True).tail(12)

    plt.figure(figsize=(8, 5.5))
    top_features.plot(kind="barh", color="#1F4E79")
    plt.title("Top 12 Most Important Features (Random Forest)", fontweight="bold")
    plt.xlabel("Feature Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig("outputs/charts/07_feature_importance.png", dpi=150)
    plt.close()

    # Print detailed classification report for the best model
    print("--- Detailed Classification Report: Random Forest ---")
    rf_pred = rf_pipeline.predict(X_test)
    print(classification_report(y_test, rf_pred, target_names=["Legitimate (0)", "Fraud (1)"]))
    print("All 4 evaluation charts saved successfully to outputs/charts/")


if __name__ == "__main__":
    evaluate_all_models()