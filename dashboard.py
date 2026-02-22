import streamlit as st
import requests

st.set_page_config(page_title="Churn Prediction", layout="centered")

st.title("📊 Customer Churn Prediction System")
st.write("Predict whether a customer will leave the service.")

tenure = st.slider("Tenure (months)", 1, 72)
monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0)

if st.button("Predict"):
    data = {
        "tenure": tenure,
        "MonthlyCharges": monthly_charges
    }

    res = requests.post("http://127.0.0.1:5000/predict", json=data)

    if res.status_code == 200:
        result = res.json()

        # 🎯 Business insight
        if result["churn"] == 1:
            st.error("⚠️ Customer likely to churn")
            st.write("💡 Suggestion: Offer discount or support.")
        else:
            st.success("✅ Customer likely to stay")

        st.write(f"Churn Probability: {result['probability']:.2f}")
        st.write(f"Model Accuracy: {result['accuracy']:.2f}")

    else:
        st.error("API error")