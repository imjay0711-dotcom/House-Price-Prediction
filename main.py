from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
from pathlib import Path
import pandas as pd

#Create FastAPI application
app=FastAPI(
    title="House Price Prediction API",
    description="Machine Learning API using Random Forest",
    version="1.0.0"
)

#Define input features for house price prediction
class HouseFeatures(BaseModel):
    MedInc: float = Field(ge=0, le=15.0001)
    HouseAge: float = Field(ge=1, le=52)
    AveRooms: float = Field(gt=0, le=141.909091)
    AveBedrms: float = Field(gt=0, le=34.066667)
    Population: float = Field(ge=3, le=35682)
    AveOccup: float = Field(gt=0, le=1243.333333)
    Latitude: float = Field(ge=32.54, le=41.95)
    Longitude: float = Field(ge=-124.35, le=-114.31)
# Define API response structure
class PredictionResponse(BaseModel):
    predicted_price: float
    currency: str

# Load the trained machine learning model
MODEL_PATH = Path(__file__).resolve().parent / "best_house_price_model.pkl"

model = joblib.load(MODEL_PATH)

print("Machine Learning model loaded successfully!")

#First API endpoint
@app.get("/")
def home():
    return {
        "message":"Welcome to House Price Prediction API",
        "status":"Running Successfully"
    }

@app.get("/health")
def health_check():
    return {
        "status": "Healthy",
        "model_loaded": model is not None
    }
#House price prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
def predict_house_price(house:HouseFeatures):
     # Convert input data into a DataFrame
    input_data=pd.DataFrame([house.model_dump()])
      # Generate prediction
    prediction=model.predict(input_data)[0]
     # Return prediction
    return {
        "predicted_price": round(float(prediction * 100000), 2),
        "currency": "USD"
    }