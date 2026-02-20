# Student Performance Prediction System

## Overview
A machine learning application that predicts student final scores based on academic indicators.
Includes data analysis, a REST API, and an interactive Streamlit dashboard.

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- FastAPI
- Streamlit

## How to Run

### Install dependencies
pip install -r requirements.txt

### Run Streamlit Dashboard
streamlit run dashboard/app.py

### Run API
uvicorn api.main:app --reload