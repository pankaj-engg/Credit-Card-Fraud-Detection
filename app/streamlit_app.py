import os
import sys
import json
import pandas as pd
import streamlit as st

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data_preprocessing import load_and_clean_data
from predict import load_model, predict_transaction, FEATURE_COLUMNS

# -----------------------------------------------------------------------------
# Page Config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FraudShield Analytics | Credit Card Risk System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Clean, High-Contrast Fintech UI Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* Main canvas */
        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #F4F6F9 !important;
            color: #0F172A !important;
        }
        header[data-testid="stHeader"] {
            background: transparent;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1260px;
        }

        /* Explicit dark text on main canvas */
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] span,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stAppViewContainer"] li,
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3 {
            color: #0F172A;
        }

        /* Dark slate sidebar with crisp light text */
        section[data-testid="stSidebar"] {
            background-color: #0F172A !important;
            border-right: 1px solid #1E293B;
        }
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] div {
            color: #F1F5F9 !important;
        }

        /* Hero Banner */
        .hero {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%);
            padding: 1.65rem 2rem;
            border-radius: 14px;
            margin-bottom: 1.4rem;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.12);
        }
        .hero-pill {
            display: inline-block;
            background: rgba(56, 189, 248, 0.18);
            color: #7DD3FC !important;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .hero-title {
            color: #FFFFFF !important;
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }
        .hero-sub {
            color: #CBD5E1 !important;
            font-size: 0.96rem;
            margin: 0;
        }

        /* KPI Grid */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 1rem;
            margin-bottom: 1.4rem;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1E3A5F;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .kpi-card.green { border-top-color: #059669; }
        .kpi-card.red   { border-top-color: #DC2626; }
        .kpi-label {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #475569 !important;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.6rem;
            font-weight: 800;
            color: #0F172A !important;
            line-height: 1.2;
        }
        .kpi-note {
            font-size: 0.78rem;
            color: #64748B !important;
            margin-top: 0.25rem;
        }

        /* White Content Card */
        .panel {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
            margin-bottom: 1rem;
        }
        .panel-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A !important;
            margin-bottom: 0.7rem;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid #F1F5F9;
        }

        /* Buttons */
        [data-testid="stAppViewContainer"] .stButton > button {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }
        [data-testid="stAppViewContainer"] .stButton > button:hover {
            border-color: #1E3A5F !important;
            background-color: #F8FAFC !important;
        }
        [data-testid="stAppViewContainer"] .stButton > button[kind="primary"],
        [data-testid="stAppViewContainer"] .stFormSubmitButton > button {
            background-color: #1E3A5F !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }
        [data-testid="stAppViewContainer"] .stButton > button[kind="primary"] p,
        [data-testid="stAppViewContainer"] .stFormSubmitButton > button p {
            color: #FFFFFF !important;
        }

        /* Risk Score Result Banner */
        .risk-banner {
            border-radius: 12px;
            padding: 1.35rem 1.5rem;
            margin-top: 1rem;
            border: 1px solid;
        }
        .risk-low    { background: #ECFDF5; border-color: #6EE7B7; }
        .risk-low *  { color: #065F46 !important; }
        .risk-med    { background: #FFFBEB; border-color: #FCD34D; }
        .risk-med *  { color: #92400E !important; }
        .risk-high   { background: #FEF2F2; border-color: #FCA5A5; }
        .risk-high * { color: #991B1B !important; }

        .bar-track {
            width: 100%;
            height: 12px;
            background: rgba(15, 23, 42, 0.12);
            border-radius: 999px;
            overflow: hidden;
            margin: 0.7rem 0 0.45rem 0;
        }
        .bar-fill {
            height: 100%;
            border-radius: 999px;
        }

        /* Sidebar Model Card */
        .sb-card {
            background: #1E293B;
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            margin-top: 1.1rem;
        }
        .sb-k {
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8 !important;
            margin-top: 0.55rem;
        }
        .sb-k:first-child { margin-top: 0; }
        .sb-v {
            font-size: 0.96rem;
            font-weight: 700;
            color: #F8FAFC !important;
        }
        .sb-accent {
            color: #38BDF8 !important;
        }

        @media (max-width: 1024px) {
            .kpi-grid { grid-template-columns: repeat(2, 1fr); }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Cached Data & Model Loaders
# -----------------------------------------------------------------------------
@st.cache_data
def get_data():
    full_path = os.path.join(PROJECT_ROOT, "data", "creditcard.csv")
    sample_path = os.path.join(PROJECT_ROOT, "outputs", "sample_transactions.csv")
    if os.path.exists(full_path):
        return load_and_clean_data(full_path), False
    elif os.path.exists(sample_path):
        return pd.read_csv(sample_path), True
    return pd.DataFrame(columns=FEATURE_COLUMNS + ["Class"]), True


@st.cache_data
def get_dataset_summary():
    summary_path = os.path.join(PROJECT_ROOT, "outputs", "dataset_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            return json.load(f)
    return None


@st.cache_resource
def get_trained_model():
    return load_model(os.path.join(PROJECT_ROOT, "models", "best_model.pkl"))


@st.cache_data
def get_metrics():
    csv_path = os.path.join(PROJECT_ROOT, "outputs", "model_metrics", "model_comparison.csv")
    json_path = os.path.join(PROJECT_ROOT, "outputs", "model_metrics", "best_model_summary.json")
    df_m = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame()
    summary = {}
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            summary = json.load(f)
    return df_m, summary


def render_hero(badge: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-pill">{badge}</div>
            <div class="hero-title">{title}</div>
            <p class="hero-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_chart(filename: str, caption: str = ""):
    path = os.path.join(PROJECT_ROOT, "outputs", "charts", filename)
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.warning(f"Chart not found: `{filename}`. Run the EDA notebook or `src/evaluate_model.py` first.")


df, is_sample_mode = get_data()
dataset_summary = get_dataset_summary()
model = get_trained_model()
metrics_df, best_summary = get_metrics()

best_name = best_summary.get("best_model", "Random Forest")
best_pr_auc = best_summary.get("best_pr_auc", "0.8014")
record_count = dataset_summary["total_tx"] if dataset_summary else len(df)

# -----------------------------------------------------------------------------
# Sidebar Navigation
# -----------------------------------------------------------------------------
st.sidebar.markdown("## 🛡️ FraudShield")
st.sidebar.caption("Credit Card Risk Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Exploratory Data Analysis",
        "Model Performance",
        "Fraud Prediction",
        "Risk Insights",
    ],
)

st.sidebar.markdown(
    f"""
    <div class="sb-card">
        <div class="sb-k">Active Model</div>
        <div class="sb-v">{best_name}</div>
        <div class="sb-k">Test PR-AUC</div>
        <div class="sb-v sb-accent">{best_pr_auc}</div>
        <div class="sb-k">Clean Records</div>
        <div class="sb-v">{record_count:,}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# -----------------------------------------------------------------------------
if page == "Overview":
    render_hero(
        "Risk Intelligence Overview",
        "Credit Card Fraud Detection & Risk Analysis",
        "Machine learning system for identifying fraudulent transactions and supporting financial risk decisions.",
    )

    if dataset_summary:
        total_tx = dataset_summary["total_tx"]
        fraud_tx = dataset_summary["fraud_tx"]
        legit_tx = dataset_summary["legit_tx"]
        fraud_pct = dataset_summary["fraud_pct"]
        total_amount = dataset_summary["total_amount"]
    else:
        total_tx = len(df)
        fraud_tx = int(df["Class"].sum())
        legit_tx = total_tx - fraud_tx
        fraud_pct = (fraud_tx / total_tx) * 100 if total_tx else 0.0
        total_amount = df["Amount"].sum()

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Total Transactions</div>
                <div class="kpi-value">{total_tx:,}</div>
                <div class="kpi-note">After deduplication</div>
            </div>
            <div class="kpi-card green">
                <div class="kpi-label">Legitimate</div>
                <div class="kpi-value">{legit_tx:,}</div>
                <div class="kpi-note">Class 0 records</div>
            </div>
            <div class="kpi-card red">
                <div class="kpi-label">Fraudulent</div>
                <div class="kpi-value">{fraud_tx:,}</div>
                <div class="kpi-note">Class 1 confirmed</div>
            </div>
            <div class="kpi-card red">
                <div class="kpi-label">Fraud Rate</div>
                <div class="kpi-value">{fraud_pct:.3f}%</div>
                <div class="kpi-note">Extreme imbalance</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Total Volume</div>
                <div class="kpi-value">${total_amount / 1e6:.2f}M</div>
                <div class="kpi-note">${total_amount:,.0f} total</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_l, col_r = st.columns([1.2, 1])
    with col_l:
        st.markdown('<div class="panel"><div class="panel-title">Business Problem & Approach</div>', unsafe_allow_html=True)
        st.write(
            "Fraudulent transactions make up less than **0.2%** of total card volume in this dataset, yet carry "
            "major financial losses. A naive model predicting every transaction as legitimate hits **99.83% accuracy** "
            "while missing every fraud case."
        )
        st.write(
            "This pipeline uses **duplicate removal**, **stratified train/test splitting**, "
            "**balanced class weighting**, and **PR-AUC model selection** to detect fraud while keeping "
            "false alarms low for banking analysts."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_r:
        st.markdown('<div class="panel"><div class="panel-title">Pipeline Highlights</div>', unsafe_allow_html=True)
        st.markdown(
            """
- **Data Quality:** 1,081 duplicates removed before splitting to avoid leakage.
- **Imbalance Handling:** `class_weight="balanced"` across all classifiers.
- **Winning Model:** Random Forest (`PR-AUC = 0.8014`, `Precision = 82.6%`).
- **Actionable Risk Tiers:** Automated mapping to **Low**, **Medium**, and **High**.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# PAGE 2: EXPLORATORY DATA ANALYSIS
# -----------------------------------------------------------------------------
elif page == "Exploratory Data Analysis":
    render_hero(
        "Exploratory Analysis",
        "Transaction Patterns & Class Imbalance",
        "Interactive amount filtering and visual analysis across cleaned credit card records.",
    )

    if is_sample_mode:
        st.info(
            "Running in **Cloud Demo Mode**: full dataset charts are displayed below. "
            "Place `data/creditcard.csv` locally to enable the interactive row-level amount slider."
        )
    else:
        st.markdown('<div class="panel"><div class="panel-title">Filter by Transaction Amount</div>', unsafe_allow_html=True)
        max_amt = float(df["Amount"].quantile(0.99))
        amt_range = st.slider(
            "Amount Range ($)",
            min_value=0.0,
            max_value=round(max_amt, 2),
            value=(0.0, round(max_amt, 2)),
        )
        filtered_df = df[(df["Amount"] >= amt_range[0]) & (df["Amount"] <= amt_range[1])]
        f_rate = (filtered_df["Class"].mean() * 100) if len(filtered_df) > 0 else 0.0

        fc1, fc2, fc3 = st.columns(3)
        fc1.metric("Filtered Transactions", f"{len(filtered_df):,}")
        fc2.metric("Fraud Count in Range", f"{int(filtered_df['Class'].sum()):,}")
        fc3.metric("Fraud Rate in Range", f"{f_rate:.4f}%")
        st.markdown("</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="panel"><div class="panel-title">Class Distribution (Log Scale)</div>', unsafe_allow_html=True)
        show_chart("01_class_distribution.png")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="panel"><div class="panel-title">Correlation Heatmap</div>', unsafe_allow_html=True)
        show_chart("03_correlation_heatmap.png")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel"><div class="panel-title">Amount Distribution & 24-Hour Density</div>', unsafe_allow_html=True)
    show_chart("02_amount_and_time_analysis.png")
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# PAGE 3: MODEL PERFORMANCE
# -----------------------------------------------------------------------------
elif page == "Model Performance":
    render_hero(
        "Model Evaluation",
        "Classifier Comparison & Threshold Curves",
        "Stratified test-set evaluation prioritizing Precision-Recall AUC over raw accuracy.",
    )

    if not metrics_df.empty:
        st.markdown('<div class="panel"><div class="panel-title">Test-Set Metrics Comparison</div>', unsafe_allow_html=True)
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        st.success(
            f"**Selected Production Model:** {best_name} — chosen for the highest **PR-AUC ({best_pr_auc})**, "
            "delivering strong fraud detection with far fewer false alarms than Logistic Regression."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel"><div class="panel-title">Confusion Matrices</div>', unsafe_allow_html=True)
    show_chart("04_confusion_matrices.png")
    st.markdown("</div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="panel"><div class="panel-title">ROC Curves</div>', unsafe_allow_html=True)
        show_chart("05_roc_curves.png")
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="panel"><div class="panel-title">Precision-Recall Curves</div>', unsafe_allow_html=True)
        show_chart("06_precision_recall_curves.png")
        st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# PAGE 4: FRAUD PREDICTION
# -----------------------------------------------------------------------------
elif page == "Fraud Prediction":
    render_hero(
        "Live Scoring Engine",
        "Real-Time Transaction Risk Assessment",
        "Score individual transactions using the saved preprocessing and Random Forest pipeline.",
    )

    if "tx_inputs" not in st.session_state:
        st.session_state["tx_inputs"] = {col: 0.0 for col in FEATURE_COLUMNS}

    b1, b2, b3, _ = st.columns([1.25, 1.25, 0.9, 2])
    if b1.button("Load Sample Legitimate", use_container_width=True):
        legit_rows = df[df["Class"] == 0]
        if not legit_rows.empty:
            st.session_state["tx_inputs"] = legit_rows.iloc[0].drop("Class").to_dict()
    if b2.button("Load Sample Fraud", use_container_width=True):
        fraud_rows = df[df["Class"] == 1]
        if not fraud_rows.empty:
            st.session_state["tx_inputs"] = fraud_rows.iloc[0].drop("Class").to_dict()
    if b3.button("Reset Zeros", use_container_width=True):
        st.session_state["tx_inputs"] = {col: 0.0 for col in FEATURE_COLUMNS}

    st.markdown('<div class="panel"><div class="panel-title">Transaction Parameters</div>', unsafe_allow_html=True)
    with st.form("prediction_form"):
        c_time, c_amt = st.columns(2)
        tx_data = {
            "Time": c_time.number_input(
                "Time (seconds since first transaction)",
                value=float(st.session_state["tx_inputs"]["Time"]),
            ),
            "Amount": c_amt.number_input(
                "Amount ($)",
                min_value=0.0,
                value=float(st.session_state["tx_inputs"]["Amount"]),
            ),
        }

        with st.expander("PCA Features (V1 – V28)", expanded=False):
            cols = st.columns(4)
            for i in range(1, 29):
                col_name = f"V{i}"
                tx_data[col_name] = cols[(i - 1) % 4].number_input(
                    col_name,
                    value=float(st.session_state["tx_inputs"][col_name]),
                    format="%.4f",
                )

        submitted = st.form_submit_button("Analyze Transaction Risk", type="primary")
    st.markdown("</div>", unsafe_allow_html=True)

    if submitted:
        result = predict_transaction(tx_data, model=model)
        prob_pct = result["fraud_probability"] * 100
        tier = result["risk_category"]

        if tier == "High":
            cls, bar_col, rec = (
                "risk-high",
                "#DC2626",
                "Flag for immediate manual review or temporary card hold.",
            )
        elif tier == "Medium":
            cls, bar_col, rec = (
                "risk-med",
                "#D97706",
                "Trigger step-up verification (OTP or banking app confirmation).",
            )
        else:
            cls, bar_col, rec = (
                "risk-low",
                "#059669",
                "Consistent with legitimate activity — eligible for auto-approval.",
            )

        st.markdown(
            f"""
            <div class="risk-banner {cls}">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <div>
                        <div style="font-size:0.74rem; text-transform:uppercase; letter-spacing:0.06em; font-weight:700;">Risk Assessment</div>
                        <div style="font-size:1.45rem; font-weight:800;">{result['label']} &nbsp;•&nbsp; {tier.upper()} RISK</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:0.74rem; text-transform:uppercase; letter-spacing:0.06em; font-weight:700;">Fraud Score</div>
                        <div style="font-size:1.65rem; font-weight:800;">{prob_pct:.2f}%</div>
                    </div>
                </div>
                <div class="bar-track">
                    <div class="bar-fill" style="width:{min(prob_pct, 100):.1f}%; background:{bar_col};"></div>
                </div>
                <div style="font-size:0.9rem;"><strong>Recommended Action:</strong> {rec}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Disclaimer: This output is a probabilistic model prediction based on historical patterns, "
            "not a confirmed fraud finding. Apply human review and banking policy before taking account action."
        )

# -----------------------------------------------------------------------------
# PAGE 5: RISK INSIGHTS
# -----------------------------------------------------------------------------
elif page == "Risk Insights":
    render_hero(
        "Risk Strategy",
        "Key Risk Drivers & Monitoring Recommendations",
        "Translating Random Forest feature importances into actionable banking controls.",
    )

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.markdown('<div class="panel"><div class="panel-title">Top 12 Influential Features</div>', unsafe_allow_html=True)
        show_chart("07_feature_importance.png")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="panel"><div class="panel-title">Transaction Amount Summary</div>', unsafe_allow_html=True)
        if dataset_summary and "amount_stats" in dataset_summary:
            amt_stats = (
                pd.DataFrame.from_dict(dataset_summary["amount_stats"], orient="index")
                .rename(index={"0": "Legitimate (0)", "1": "Fraudulent (1)"})
                .round(2)
            )
        else:
            amt_stats = (
                df.groupby("Class")["Amount"]
                .agg(["count", "mean", "median", "max"])
                .rename(index={0: "Legitimate (0)", 1: "Fraudulent (1)"})
                .round(2)
            )
        st.dataframe(amt_stats, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel"><div class="panel-title">Recommended Controls</div>', unsafe_allow_html=True)
        st.markdown(
            """
1. **Tiered Decisioning:** Auto-approve `< 30%`, challenge `30%–69%` with OTP/2FA, and review `>= 70%`.
2. **Threshold Tuning:** Shift the cutoff based on false-alarm cost vs. missed-fraud cost.
3. **Drift Monitoring:** Track PR-AUC over time and retrain periodically on newly labeled disputes.
4. **Micro-Charge Alerts:** Watch for repeated small-amount card-testing probes before high-value charges.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)