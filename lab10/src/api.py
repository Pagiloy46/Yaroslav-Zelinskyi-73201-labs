
import sys
from pathlib import Path
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import load_model
from preprocessing import preprocess_image


model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    print("Loading Fashion-MNIST model...")
    model = load_model()
    print("Model loaded and ready.")

    yield

    model = None


app = FastAPI(
    title="Fashion-MNIST Inference API",
    description="CNN image classification service",
    version="1.0.0",
    lifespan=lifespan
)


class PredictionRequest(BaseModel):
    image: list[list[float]]


class PredictionResponse(BaseModel):
    predicted_class: int
    confidence: float
    probabilities: list[float]


@app.get("/health")
async def health():
    return {
        "status": "healthy" if model is not None else "not ready",
        "model_loaded": model is not None
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    try:
        input_tensor = preprocess_image(request.image)
    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    try:
        with torch.no_grad():
            logits = model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        predicted_class = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[predicted_class].item())

        return PredictionResponse(
            predicted_class=predicted_class,
            confidence=confidence,
            probabilities=probabilities.tolist()
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(error)}"
        )
