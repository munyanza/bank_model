from fastapi import FastAPI
from pydantic import BaseModel 
import joblib 
import pandas as pd



model = joblib.load("model.joblib")

app = FastAPI(title="BANK PREDICTION API")

class CustomerData(BaseModel):
    age: int
    job: str
    marital: str
    education: str
    default: str
    balance: int
    housing: str
    loan: str
    contact: str
    day: int
    month: str
    duration: int
    campaign: int
    pdays: int
    previous: int
    poutcome: str

@app.get("/")
def home():
    return {"message: welcome to bank prediction API"}

@app.post("/predict")
def predict(data :CustomerData):

    df = pd.DataFrame([data.model_dump()])

    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0][1]

    prob_percent = round(float(probability * 100),1)

    return {
        "Prediction":"Yes" if prediction == 1 else "No",
        "Probability": f"{prob_percent}%"
    }