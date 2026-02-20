# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.data_loader import load_data
from src.preprocessing import split_data
from src.model import train_model

st.set_page_config(page_title="Student Performance Predictor")

st.title("🎓 Student Performance Prediction Dashboard")

data = load_data("data/student_data.csv")
X_train, X_test, y_train, y_test = split_data(data)
model = train_model(X_train, y_train)

st.sidebar.header("Student Inputs")

study_hours = st.sidebar.slider("Study Hours", 0.0, 10.0, 5.0)
attendance = st.sidebar.slider("Attendance (%)", 0, 100, 75)
previous_score = st.sidebar.slider("Previous Score", 0, 100, 60)

input_df = pd.DataFrame(
    [[study_hours, attendance, previous_score]],
    columns=["study_hours", "attendance", "previous_score"]
)

if st.button("Predict"):
    prediction = model.predict(input_df)
    st.success(f"Predicted Final Score: {prediction[0]:.2f}")

st.subheader("Dataset Preview")
st.dataframe(data)

st.subheader("Study Hours vs Final Score")
fig, ax = plt.subplots()
ax.scatter(data["study_hours"], data["final_score"])
ax.set_xlabel("Study Hours")
ax.set_ylabel("Final Score")
st.pyplot(fig)