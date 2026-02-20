# -*- coding: utf-8 -*-
from fastapi import FastAPI
import pandas as pd

from src.data_loader import load_data
from src.preprocessing import split_data
from src.model import train_model

app = FastAPI()

data = load_data("data/student_data.csv")
X_train, X_test, y_train, y_test = split_data(data)
model = train_model(X_train, y_train)

@app.post("/predict")
def predict(study_hours: float, attendance: float, previous_score: float):
    df = pd.DataFrame(
        [[study_hours, attendance, previous_score]],
        columns=["study_hours", "attendance", "previous_score"]
    )
    prediction = model.predict(df)
    return {"predicted_final_score": round(prediction[0], 2)}