import joblib
import pandas as pd

MODEL_PATH = "models/best_model.pkl"
FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def load_model(model_path: str = MODEL_PATH):
    """Load the saved preprocessing + ML model pipeline."""
    return joblib.load(model_path)


def get_risk_category(probability: float) -> str:
    """Map a fraud probability score to a business-friendly risk tier."""
    if probability >= 0.70:
        return "High"
    elif probability >= 0.30:
        return "Medium"
    else:
        return "Low"


def predict_transaction(transaction_data: dict, model=None) -> dict:
    """
    Predict fraud class, probability, and risk category for a single transaction.
    Uses the exact feature order expected by the trained pipeline.
    """
    if model is None:
        model = load_model()

    # Build a 1-row DataFrame in the exact column order used during training
    row = {col: float(transaction_data.get(col, 0.0)) for col in FEATURE_COLUMNS}
    input_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    pred_class = int(model.predict(input_df)[0])
    fraud_proba = float(model.predict_proba(input_df)[0, 1])
    risk_category = get_risk_category(fraud_proba)

    return {
        "prediction": pred_class,
        "label": "Potentially Fraudulent" if pred_class == 1 else "Legitimate",
        "fraud_probability": round(fraud_proba, 4),
        "risk_category": risk_category,
    }


if __name__ == "__main__":
    # Quick smoke test using a realistic sample from your dataset
    from data_preprocessing import load_and_clean_data

    df = load_and_clean_data()
    model = load_model()

    sample_legit = df[df["Class"] == 0].iloc[0].drop("Class").to_dict()
    sample_fraud = df[df["Class"] == 1].iloc[0].drop("Class").to_dict()

    print("--- Test 1: Known Legitimate Transaction ---")
    print(predict_transaction(sample_legit, model))

    print("\n--- Test 2: Known Fraudulent Transaction ---")
    print(predict_transaction(sample_fraud, model))