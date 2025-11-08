
import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load your trained model
model = joblib.load("best_model.pkl")

st.title("💳 Loan Eligibility Prediction App")
st.write("Enter applicant details below:")

# Collect inputs
income = st.number_input("Applicant Income", min_value=0)
loan_amount = st.number_input("Loan Amount", min_value=0)
term = st.selectbox("Loan Term", [36, 60])
credit_history = st.selectbox("Credit History (0 = Bad, 1 = Good)", [0, 1])

# Preprocess inputs EXACTLY like training
log_income = np.log1p(income)
log_loan_amount = np.log1p(loan_amount)
term_binary = 1 if term == 60 else 0

# Create dataframe with correct feature names
input_data = pd.DataFrame({
    'log_income': [log_income],
    'log_loan_amount': [log_loan_amount],
    'term_binary': [term_binary],
    'credit_history': [credit_history]
})

st.write("### Input Data Sent to Model:")
st.dataframe(input_data)

# Predict
    
    # ✅ Enforce logical rule
if st.button("Predict"):
    prediction = model.predict(input_data)

    # Invert the prediction logic because "1" in your dataset means "defaulted"
    if prediction[0] == 0:
        st.success("✅ Loan Approved!")
    else:
        st.error("❌ Loan Not Approved.")
