import streamlit as st
import joblib
st.title("Customer Churn Prediction")
model = joblib.load("customer_churn_model.pkl")
st.success("Model Loaded Successfully!")

import streamlit as st
import pandas as pd
import joblib
# Load files
model = joblib.load("customer_churn_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.title("Customer Churn Prediction")

# Inputs
tenure = st.number_input("Tenure", 0, 72, 12)
monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)

contract = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
internet = st.selectbox("Internet Service", ["DSL","Fiber optic","No"])
payment = st.selectbox("Payment Method",
["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])

# Create dataframe
data = {
    "tenure":[tenure],
    "MonthlyCharges":[monthly],
    "Contract":[contract],
    "InternetService":[internet],
    "PaymentMethod":[payment]
}

df = pd.DataFrame(data)

# One-hot encoding
df = pd.get_dummies(df)

# Match training columns
df = df.reindex(columns=columns, fill_value=0)

# Scale numerical columns
num_cols = ["tenure","MonthlyCharges"]
df[num_cols] = scaler.transform(df[num_cols])

if st.button("Predict"):
    pred = model.predict(df)

    if pred[0] == 1:
        st.error("⚠️ Customer Will Churn")
    else:
        st.success("✅ Customer Will Not Churn")