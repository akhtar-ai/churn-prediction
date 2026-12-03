import sys, json
from pathlib import Path
import pandas as pd
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from preprocess import prepare

@st.cache_resource
def load_files():
    model = joblib.load(ROOT / "churn_model.pkl")

    with open(ROOT / "columns.json") as f:
        columns = json.load(f)

    with open(ROOT / "config.json") as f:
        config = json.load(f)

    return model, columns, config

model, columns, config = load_files()

st.title("Customer Churn Predictor")
st.write("Upload a customer CSV and see who is likely to leave, so your team can contact them first.")

threshold = st.sidebar.slider("Risk threshold (lower = flag more customers)",
                              0.05, 0.90, float(config["threshold"]), 0.05)

file = st.file_uploader("Upload customer CSV", type="csv")

# Remember the sample-data click, so moving the slider does not lose it
if st.button("Use sample data"):
    st.session_state["use_sample"] = True
if file is not None:
    st.session_state["use_sample"] = False
if file is None and st.session_state.get("use_sample"):
    file = ROOT / "app" / "sample_customers.csv"

if file is not None:
    raw = pd.read_csv(file)
    X = prepare(raw, columns)

    raw["Churn_Probability"] = model.predict_proba(X)[:, 1].round(3)
    raw["High_Risk"] = raw["Churn_Probability"] >= threshold

    c1, c2 = st.columns(2)
    c1.metric("Customers", len(raw))
    c2.metric("Flagged high risk", int(raw["High_Risk"].sum()))

    show = raw.sort_values("Churn_Probability", ascending=False)
    st.dataframe(show)
    st.download_button("Download results (CSV)", show.to_csv(index=False), "churn_predictions.csv")
