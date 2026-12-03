import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

# preprocess.py is in the repository root alongside app.py.
from preprocess import prepare


@st.cache_resource
def load_files():
    model = joblib.load(ROOT / "churn_model.pkl")

    with open(ROOT / "columns.json", encoding="utf-8") as f:
        columns = json.load(f)

    with open(ROOT / "config.json", encoding="utf-8") as f:
        config = json.load(f)

    return model, columns, config


st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="wide")
st.title("Customer Churn Predictor")
st.write(
    "Upload a customer CSV or use the included sample file to estimate "
    "which customers may be likely to leave."
)

try:
    model, columns, config = load_files()
except Exception as exc:
    st.error(f"Could not load the model files: {exc}")
    st.info(
        "Check that churn_model.pkl, columns.json, and config.json "
        "are in the same GitHub folder as app.py."
    )
    st.stop()

threshold = st.sidebar.slider(
    "Risk threshold (lower = flag more customers)",
    min_value=0.05,
    max_value=0.90,
    value=float(config["threshold"]),
    step=0.05,
)

uploaded_file = st.file_uploader("Upload customer CSV", type=["csv"])

sample_path = ROOT / "sample_customers.csv"

if uploaded_file is not None:
    st.session_state["use_sample"] = False

if st.button("Use sample data"):
    st.session_state["use_sample"] = True

if uploaded_file is not None:
    data_source = uploaded_file
elif st.session_state.get("use_sample", False):
    if sample_path.exists():
        data_source = sample_path
    else:
        st.error(
            "Sample file not found. Add sample_customers.csv to the "
            "GitHub repository root, in the same folder as app.py."
        )
        st.stop()
else:
    data_source = None

if data_source is not None:
    try:
        raw = pd.read_csv(data_source)

        required_raw_columns = [
            "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
            "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
            "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
        ]
        missing = [col for col in required_raw_columns if col not in raw.columns]

        if missing:
            st.error("Your CSV is missing required columns: " + ", ".join(missing))
            st.stop()

        X = prepare(raw, columns)
        probabilities = model.predict_proba(X)[:, 1]

        results = raw.copy()
        results["Churn_Probability"] = probabilities.round(3)
        results["High_Risk"] = results["Churn_Probability"] >= threshold

        col1, col2 = st.columns(2)
        col1.metric("Customers", len(results))
        col2.metric("Flagged high risk", int(results["High_Risk"].sum()))

        st.subheader("Customer predictions")
        show = results.sort_values("Churn_Probability", ascending=False)
        st.dataframe(show, use_container_width=True)

        csv_bytes = show.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download results (CSV)",
            data=csv_bytes,
            file_name="churn_predictions.csv",
            mime="text/csv",
        )
    except Exception as exc:
        st.error(f"Could not process this CSV: {exc}")
