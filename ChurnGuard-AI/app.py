import streamlit as st
import pandas as pd
import joblib


# Load Model

pipeline = joblib.load(
    "models/churnguard_pipeline.pkl"
)


# Page Config

st.set_page_config(
    page_title="ChurnGuard AI",
    page_icon="🛡️",
    layout="wide"
)


st.title("🛡️ ChurnGuard AI")
st.subheader(
    "Customer Churn Prediction System"
)


st.divider()


# Input Fields

col1, col2 = st.columns(2)


with col1:

    complaints = st.number_input(
        "Complaints",
        min_value=0,
        max_value=10,
        value=1
    )


    support_calls = st.number_input(
        "Support Calls",
        min_value=0,
        max_value=20,
        value=5
    )


    monthly_charges = st.number_input(
        "Monthly Charges",
        value=120.0
    )


    transactions = st.number_input(
        "Total Transactions",
        value=50
    )


    credit_score = st.number_input(
        "Credit Score",
        value=620
    )


with col2:

    salary = st.number_input(
        "Estimated Salary",
        value=90000.0
    )


    age = st.number_input(
        "Age",
        value=45
    )


    satisfaction = st.number_input(
        "Satisfaction Score",
        min_value=1,
        max_value=10,
        value=3
    )


    tenure = st.number_input(
        "Tenure",
        value=5
    )


    balance = st.number_input(
        "Balance",
        value=75000.0
    )



# Prediction

if st.button("Predict Churn"):


    input_data = pd.DataFrame({

        "Complaints":[complaints],
        "SupportCalls":[support_calls],
        "MonthlyCharges":[monthly_charges],
        "TotalTransactions":[transactions],
        "CreditScore":[credit_score],
        "EstimatedSalary":[salary],
        "Age":[age],
        "SatisfactionScore":[satisfaction],
        "Tenure":[tenure],
        "Balance":[balance]

    })


    probability = pipeline.predict_proba(
        input_data
    )[0][1]


    threshold = 0.30


    if probability >= threshold:

        st.error(
            "⚠️ Customer Will Churn"
        )

    else:

        st.success(
            "✅ Customer Will Stay"
        )


    st.metric(
        "Churn Probability",
        f"{probability:.2%}"
    )