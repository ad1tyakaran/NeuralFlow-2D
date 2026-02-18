# main.py
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import tensorflow as tf
import joblib

app = FastAPI()

# 1. Enable CORS (Allows your website to talk to this python script)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Load the Brain & The Math
print("Loading AI Model...")
# compile=False fixes the error you saw earlier
model = tf.keras.models.load_model("airfoil_predictor.h5", compile=False)
scaler = joblib.load("scaler.pkl")
print("AI Ready!")

# 3. Define the Data Format
class DesignRequest(BaseModel):
    y_points: list[float]  # The 33 points from the drawing
    angle: float
    reynolds: float

@app.post("/predict")
async def predict_aerodynamics(data: DesignRequest):
    # a. Get the data
    y_shape = np.array(data.y_points)
    
    # b. Combine into the list of 35 inputs [33 shape + 1 angle + 1 speed]
    # We must reshape it to look exactly like the training data
    raw_input = np.concatenate([y_shape, [data.angle], [data.reynolds]])
    
    # c. Scale it (Convert 'pixels' to 'machine numbers')
    input_vector = raw_input.reshape(1, -1)
    scaled_input = scaler.transform(input_vector)
    
    # d. Predict
    prediction = model.predict(scaled_input)
    cd, cl, cm = prediction[0]
    
    return {
        "drag": float(cd),
        "lift": float(cl),
        "moment": float(cm)
    }

# Run with: uvicorn main:app --reload