import streamlit as st
import pickle
import numpy as np

# Load the trained model
with open("insurance_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("💰 Insurance Cost Prediction")
st.write("Enter your details to predict insurance charges.")

# Inputs
age = st.number_input("Age", 18, 100, 30)
sex = st.selectbox("Sex", ["Male", "Female"])
bmi = st.number_input("BMI", 10.0, 50.0, 25.0)
children = st.number_input("Number of Children", 0, 10, 0)
smoker = st.selectbox("Smoker", ["Yes", "No"])
region = st.selectbox("Region", ["Southeast", "Southwest", "Northeast", "Northwest"])

# Encode categorical variables same as training
sex_map = {"Male": 1, "Female": 0}
smoker_map = {"Yes": 1, "No": 0}
region_map = {"Southeast": 2, "Southwest": 3, "Northeast": 1, "Northwest": 0}

input_data = np.array([[age,
                        sex_map[sex],
                        bmi,
                        children,
                        smoker_map[smoker],
                        region_map[region]]])

if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Insurance Charges: ${prediction:.2f}")
