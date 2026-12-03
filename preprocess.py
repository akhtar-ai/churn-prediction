import pandas as pd

def prepare(raw_df, columns):
    """Turn a raw customer table (original Telco format) into model-ready columns."""
    df = raw_df.copy()

    # 1. Remove columns the model does not use (if they exist)
    df = df.drop(columns=["customerID", "Churn"], errors="ignore")

    # 2. TotalCharges: text -> number, blanks become 0 (new customers)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # 3. Merge "No internet service" / "No phone service" into "No"
    fix_cols = ["MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]
    for col in fix_cols:
        df[col] = df[col].replace({"No internet service": "No", "No phone service": "No"})

    # 4. Yes/No -> 1/0 and gender -> 1/0
    yes_no = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"] + fix_cols
    for col in yes_no:
        df[col] = df[col].map({"Yes": 1, "No": 0})
    df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

    # 5. One-hot encode WITHOUT drop_first, then keep only the columns the model knows.
    #    (reindex also adds any missing column as 0, so the column order is always correct)
    df = pd.get_dummies(df, columns=["InternetService", "Contract", "PaymentMethod"], dtype=int)
    return df.reindex(columns=columns, fill_value=0)
