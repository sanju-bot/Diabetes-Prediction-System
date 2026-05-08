import streamlit as st
import numpy as np
import pickle

from database import collection

# =========================
# LOAD MODEL FILES
# =========================

model = pickle.load(
    open("models/best_model.pkl", "rb")
)

scaler = pickle.load(
    open("models/scaler.pkl", "rb")
)

feature_names = pickle.load(
    open("models/feature_names.pkl", "rb")
)

gender_encoder = pickle.load(
    open("models/gender_encoder.pkl", "rb")
)

smoking_encoder = pickle.load(
    open("models/smoking_encoder.pkl", "rb")
)

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Diabetes Prediction System",
    layout="centered"
)

# =========================
# TITLE
# =========================

st.title(
    "Diabetes Disease Prediction System"
)

st.subheader(
    "Healthcare Analytics using Machine Learning"
)

st.write(
    "Enter patient medical details to predict diabetes risk."
)

# =========================
# PATIENT INPUTS
# =========================

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=25
)

hypertension = st.selectbox(
    "Hypertension",
    [0, 1]
)

heart_disease = st.selectbox(
    "Heart Disease",
    [0, 1]
)

smoking_history = st.selectbox(
    "Smoking History",
    [
        "never",
        "No Info",
        "current",
        "former",
        "ever",
        "not current"
    ]
)

bmi = st.number_input(
    "BMI",
    min_value=10.0,
    max_value=60.0,
    value=22.0
)

HbA1c_level = st.number_input(
    "HbA1c Level",
    min_value=3.0,
    max_value=15.0,
    value=5.5
)

blood_glucose_level = st.number_input(
    "Blood Glucose Level",
    min_value=50,
    max_value=300,
    value=100
)

# =========================
# PREDICTION BUTTON
# =========================

if st.button("Predict Diabetes"):

    try:

        # =========================
        # ENCODE INPUTS
        # =========================

        gender_encoded = gender_encoder.transform(
            [gender]
        )[0]

        smoking_encoded = smoking_encoder.transform(
            [smoking_history]
        )[0]

        # =========================
        # CREATE INPUT ARRAY
        # =========================

        input_data = np.array([[
            gender_encoded,
            age,
            hypertension,
            heart_disease,
            smoking_encoded,
            bmi,
            HbA1c_level,
            blood_glucose_level
        ]])

        # =========================
        # SCALE DATA
        # =========================

        input_data = scaler.transform(
            input_data
        )

        # =========================
        # PREDICTION
        # =========================

        prediction = model.predict(
            input_data
        )

        # =========================
        # RESULT DISPLAY
        # =========================

        if prediction[0] == 1:

            result = "Diabetes Detected"

            risk = "High"

            st.error(result)

        else:

            result = "No Diabetes Detected"

            risk = "Low"

            st.success(result)

        st.warning(
            f"Risk Level: {risk}"
        )

        # =========================
        # SAVE TO DATABASE
        # =========================

        patient_data = {

            "gender": gender,

            "age": age,

            "hypertension": hypertension,

            "heart_disease": heart_disease,

            "smoking_history": smoking_history,

            "bmi": bmi,

            "HbA1c_level": HbA1c_level,

            "blood_glucose_level": blood_glucose_level,

            "prediction": result,

            "risk_level": risk
        }

        collection.insert_one(patient_data)

        st.info(
            "Prediction Saved to MongoDB Database"
        )

    except Exception as e:

        st.error(
            f"Error: {e}"
        )