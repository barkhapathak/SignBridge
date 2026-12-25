
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
from pathlib import Path

# Load trained Random Forest model
MODEL_PATH = Path(__file__).parent / "signbridge_model.pkl"
model = joblib.load(MODEL_PATH)

app = FastAPI(title="SignBridge ML API")

# Allow React frontend to communicate with Python API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictionInput(BaseModel):
    features: list[float]

@app.get("/")
def home():
    return {"message": "SignBridge ML API is running!"}

@app.get("/health")
def health():
    return {"status": "ready", "model": "Random Forest"}

@app.post("/predict")
def predict(data: PredictionInput):

    if len(data.features) != 63:
        raise HTTPException(
            status_code=400,
            detail="Expected exactly 63 hand landmark features"
        )

    try:
        features = np.array(data.features).reshape(1, -1)

        prediction = model.predict(features)[0]

        probabilities = model.predict_proba(features)[0]

        confidence = float(np.max(probabilities)) * 100

        return {
            "prediction": str(prediction),
            "confidence": round(confidence, 2)
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
