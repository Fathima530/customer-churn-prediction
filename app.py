import streamlit as st
import pandas as pd
import joblib

bundle = joblib.load("churn_model.joblib")
model, threshold, columns = bundle["model"], bundle["threshold"], bundle["columns"]

st.title("Customer Churn Predictor")
st.write("Enter customer details to see their churn risk.")

yn = ["No", "Yes"]
yn_net = ["No", "Yes", "No internet service"]

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", yn)
    partner = st.selectbox("Partner", yn)
    dependents = st.selectbox("Dependents", yn)
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone = st.selectbox("Phone service", yn)
    lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    monthly = st.number_input("Monthly charges", 15.0, 130.0, 70.0)
with col2:
    security = st.selectbox("Online security", yn_net)
    backup = st.selectbox("Online backup", yn_net)
    protection = st.selectbox("Device protection", yn_net)
    support = st.selectbox("Tech support", yn_net)
    tv = st.selectbox("Streaming TV", yn_net)
    movies = st.selectbox("Streaming movies", yn_net)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", yn)
    payment = st.selectbox("Payment method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])

if st.button("Predict"):
    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "MultipleLines": lines,
        "InternetService": internet, "OnlineSecurity": security,
        "OnlineBackup": backup, "DeviceProtection": protection,
        "TechSupport": support, "StreamingTV": tv, "StreamingMovies": movies,
        "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly,
        "TotalCharges": tenure * monthly,
    }])
    X_new = pd.get_dummies(row).reindex(columns=columns, fill_value=0).astype(int)
    prob = model.predict_proba(X_new)[0, 1]

    st.metric("Churn probability", f"{prob:.0%}")
    if prob >= threshold:
        st.error("High risk: this customer is likely to leave.")
        st.write("Suggested action: offer a discount or a longer contract, "
                 "or have the support team call them.")
    else:
        st.success("Low risk: this customer is likely to stay.")
