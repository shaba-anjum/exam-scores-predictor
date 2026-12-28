import streamlit as st
import pandas as pd
import joblib

# Loa d trained model
model = joblib.load("student_pass_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Student Pass/Fail Predictor",
    page_icon="🎓",
    layout="centered"
)

# App heading
st.title("🎓 Student Pass/Fail Predictor")

st.write(
    "This AI application predicts whether a student "
    "is likely to pass or fail based on study-related data."
)

st.divider()

# User inputs
st.subheader("Enter Student Details")

study_hours = st.number_input(
    "Study Hours Per Week",
    min_value=0.0,
    max_value=100.0,
    value=10.0
)

attendance = st.number_input(
    "Attendance Percentage",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

practice_tests = st.number_input(
    "Practice Tests Taken",
    min_value=0,
    max_value=100,
    value=5
)

# Prediction button
if st.button("Predict Result"):

    input_data = pd.DataFrame({
        "study_hours_per_week": [study_hours],
        "attendance_pct": [attendance],
        "practice_tests_taken": [practice_tests]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("The model predicts: PASS 🎉")
    else:
        st.error("The model predicts: FAIL")

    st.write(
        f"Predicted Pass Probability: {probability[1] * 100:.2f}%"
    )

    st.write(
        f"Predicted Fail Probability: {probability[0] * 100:.2f}%"
    )

    st.caption(
        "These are model estimates, not guaranteed examination results."
    )

# Model information
st.divider()

st.subheader("About This AI Model")

st.write("""
- Algorithm: Logistic Regression
- Purpose: Student Pass/Fail Prediction
- Inputs: Study hours, attendance and practice tests.
- Output: Predicted Pass or Fail.
""")

st.warning("""
Limitations:
This model uses only three features. It cannot consider
all factors affecting student performance. Predictions
may be inaccurate and should not be used as the only
basis for academic decisions.
""")

st.info(
    "This model should be used for educational understanding "
    "and not for making high-stakes decisions about students."
)