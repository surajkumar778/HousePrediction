from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

model = joblib.load("house_price_model.pkl")

class HouseInput(BaseModel):
    area: float

@app.get("/")
def home():
    return {
        "message": "House Price Prediction API"
    }

@app.post("/predict")
def predict(data: HouseInput):
    prediction = model.predict([[data.area]])

    return {
        "area": data.area,
        "predicted_price": float(prediction[0])
    }