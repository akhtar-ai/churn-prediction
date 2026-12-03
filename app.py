import json
from io import StringIO
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

from preprocess import prepare

# Built-in demo customers: no separate sample CSV file is required.
SAMPLE_CSV = """customerID,gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges
TEST-0001,Female,0,Yes,No,2,Yes,No,DSL,No,Yes,No,No,No,No,Month-to-month,Yes,Electronic check,53.85,108.15
TEST-0002,Male,0,No,No,45,Yes,Yes,Fiber optic,Yes,No,Yes,Yes,Yes,Yes,Two year,No,Credit card (automatic),99.90,4500.50
TEST-0003,Female,1,No,No,8,Yes,No,Fiber optic,No,No,No,No,Yes,No,Month-to-month,Yes,Electronic check,85.70,690.20
TEST-0004,Male,0,Yes,Yes,60,Yes,Yes,DSL,Yes,Yes,Yes,Yes,No,No,Two year,No,Mailed check,64.25,3855.00
TEST-0005,Female,0,Yes,No,18,Yes,No,No,No internet service,No internet service,No internet service,No internet service,No internet service,No internet service,One year,Yes,Bank transfer (automatic),20.15,362.70
"""

REQUIRED_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Customer Churn Predictor")
st.caption("Predict customer churn risk using your trained machine-learning model.")

@st.cache_resource
def load_files():
    model_path = ROOT / "churn_model.pkl"
    columns_path = ROOT / "columns.json"
    config_path = ROOT / "config.json"

    missing_files = [
        p.name for p in (model_path, columns_path, config_path) if not p.exists()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Missing model files in the same GitHub folder as app.py: "
            + ", ".join(missing_files)
        )

    model = joblib.load(model_path)
    with columns_path.open(encoding="utf-8") as f:
        columns = json.load(f)
    with config_path.open(encoding="utf-8") as f:
        config = json.load(f)
    return model, columns, config

try:
    model, columns, config = load_files()
except Exception as exc:
    st.error(f"Model files could not be loaded: {exc}")
    st.info(
        "Keep churn_model.pkl, columns.json, config.json, preprocess.py, "
        "and app.py together in the repository root."
    )
    st.stop()

default_threshold = float(config.get("threshold", 0.50))
default_threshold = min(0.90, max(0.05, default_threshold))
threshold = st.sidebar.slider(
    "Risk threshold (lower = flag more customers)",
    min_value=0.05,
    max_value=0.90,
    value=default_threshold,
    step=0.05,
)

st.subheader("Choose customer data")
mode = st.radio(
    "Data source",
    ["Use built-in sample data", "Upload my own CSV"],
    horizontal=True,
)

if mode == "Use built-in sample data":
    raw = pd.read_csv(StringIO(SAMPLE_CSV))
    st.success("Built-in sample data loaded. No file upload is needed.")
else:
    uploaded_file = st.file_uploader(
        "Choose a customer CSV file (optional in sample mode)",
        type=["csv"],
        help="Your CSV must contain the customer input columns listed below.",
    )
    if uploaded_file is None:
        st.info("Upload a CSV to run predictions, or switch to built-in sample data.")
        st.stop()
    try:
        raw = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        st.stop()

missing = [col for col in REQUIRED_COLUMNS if col not in raw.columns]
if missing:
    st.error("CSV is missing these required columns: " + ", ".join(missing))
    st.stop()

try:
    X = prepare(raw.copy(), columns)
    probabilities = model.predict_proba(X)[:, 1]

    results = raw.copy()
    results["Churn_Probability"] = probabilities.round(3)
    results["High_Risk"] = results["Churn_Probability"] >= threshold

    total = len(results)
    high_risk = int(results["High_Risk"].sum())
    average_risk = float(results["Churn_Probability"].mean()) if total else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Total customers", total)
    c2.metric("High-risk customers", high_risk)
    c3.metric("Average churn probability", f"{average_risk:.1%}")

    st.subheader("Customer predictions")
    show = results.sort_values("Churn_Probability", ascending=False)
    st.dataframe(show, use_container_width=True, hide_index=True)

    st.download_button(
        "Download predictions (CSV)",
        data=show.to_csv(index=False).encode("utf-8"),
        file_name="churn_predictions.csv",
        mime="text/csv",
    )
except Exception as exc:
    st.error(f"Prediction failed: {exc}")
    st.caption("Check that preprocess.py and the model were created from the same training features.")
