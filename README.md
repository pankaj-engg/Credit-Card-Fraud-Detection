# Credit Card Fraud Detection & Risk Analysis

An end-to-end machine learning project that detects fraudulent credit card transactions under extreme class imbalance (`0.17%` fraud) and serves real-time risk scoring through an interactive fintech **Streamlit** dashboard.

---

## Project Overview
Fraudulent transactions represent a tiny fraction of overall card activity, meaning a naive model predicting every transaction as legitimate achieves **99.83% accuracy** while catching **zero** fraud. This project builds a leak-free, modular ML pipeline that prioritizes **Precision-Recall AUC (PR-AUC)** to maximize fraud detection while keeping false alarms manageable for banking risk teams.

### Key Highlights
- **Leak-free preprocessing:** Removed **1,081 exact duplicate records** before splitting to prevent train-test data leakage.
- **Stratified splitting:** Preserved the exact fraud ratio across train (`226,980` rows, `378` fraud) and test (`56,746` rows, `95` fraud) sets.
- **Imbalance handling:** Trained all classifiers with `class_weight="balanced"` inside scikit-learn `Pipeline` objects.
- **Actionable scoring:** Maps raw model probabilities to **Low** (`< 30%`), **Medium** (`30%–69%`), and **High** (`>= 70%`) risk tiers.

---

## Model Performance Comparison (Test Set)

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Selected)* | **0.8256** | 0.7474 | **0.7845** | 0.9620 | **0.8014** |
| Logistic Regression | 0.0562 | **0.8737** | 0.1057 | **0.9658** | 0.6719 |
| Decision Tree | 0.1410 | 0.8000 | 0.2397 | 0.9074 | 0.4927 |

*Why Random Forest?* While Logistic Regression achieved a slightly higher ROC-AUC (`0.9658`), its precision was only `5.62%` (~17 false alarms per real fraud). **Random Forest** delivered the highest **PR-AUC (`0.8014`)** and **F1-Score (`0.7845`)**, catching ~75% of frauds while over 82% of its alerts are actual fraud.

---

## Project Structure

```text
Credit-Card-Fraud-Detection/
├── .streamlit/
│   └── config.toml                 # Locked light-mode fintech theme
├── app/
│   └── streamlit_app.py            # 5-page FraudShield interactive dashboard
├── data/
│   └── creditcard.csv              # Kaggle dataset (ignored in git if large)
├── models/
│   ├── best_model.pkl              # Saved Random Forest Pipeline + scaler
│   ├── decision_tree.pkl
│   ├── logistic_regression.pkl
│   └── random_forest.pkl
├── notebooks/
│   └── fraud_detection_eda.ipynb   # Exploratory Data Analysis notebook
├── outputs/
│   ├── charts/                     # Saved EDA & evaluation figures
│   └── model_metrics/
│       ├── best_model_summary.json
│       └── model_comparison.csv
├── src/
│   ├── data_preprocessing.py       # Cleaning, stratified split, scaler
│   ├── train_model.py              # Pipeline training & model selection
│   ├── evaluate_model.py           # Confusion matrices, ROC/PR curves, importance
│   └── predict.py                  # Single-transaction inference & risk tiers
├── requirements.txt
└── README.md
```

---

## Tech Stack
- **Language:** Python 3
- **Data & ML:** Pandas, NumPy, Scikit-learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Dashboard:** Streamlit

---

## How to Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/Credit-Card-Fraud-Detection.git
   cd Credit-Card-Fraud-Detection
   ```

2. **Create and activate a virtual environment**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Place the dataset**
   Download `creditcard.csv` from Kaggle and place it inside `data/creditcard.csv`.

5. **Run the ML pipeline**
   ```powershell
   python src/data_preprocessing.py
   python src/train_model.py
   python src/evaluate_model.py
   python src/predict.py
   ```

6. **Launch the Streamlit dashboard**
   ```powershell
   streamlit run app/streamlit_app.py
   ```

---

## Future Improvements
- Experiment with gradient boosting models (**XGBoost**, **LightGBM**) and compare PR-AUC against Random Forest.
- Add **SHAP** explainability on the Fraud Prediction page so analysts can see *which* features drove each individual alert.
- Add batch CSV upload scoring to the dashboard for reviewing multiple transactions at once.