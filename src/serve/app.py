from __future__ import annotations

import os
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from src.config import FEATURE_COLUMNS, MLFLOW_TRACKING_URI
from src.serve.schemas import PredictRequest, PredictResponse
from src.serve.middleware import metrics_middleware
from src.serve.logger import logger
from src.serve.model_loader import load_model_and_threshold

app = FastAPI(title="Fraud Detection API", version="1.0.0")
app.middleware("http")(metrics_middleware)

# Lazy-load model at startup
PIPELINE = None
THRESHOLD = 0.5
MODEL_SOURCE = "unknown"

@app.on_event("startup")
async def startup_event():
    global PIPELINE, THRESHOLD, MODEL_SOURCE
    ml_uri = os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    PIPELINE, THRESHOLD, MODEL_SOURCE = load_model_and_threshold(ml_uri, prefer_registry=True)
    logger.info(f"Loaded model from {MODEL_SOURCE} with threshold={THRESHOLD}")

@app.get("/health")
async def health():
    return {"status": "ok", "model_source": MODEL_SOURCE, "threshold": THRESHOLD}

@app.get("/metrics")
async def metrics():
    data = generate_latest()
    return PlainTextResponse(data.decode("utf-8"), media_type=CONTENT_TYPE_LATEST)

@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    try:
        # Ensure order: Time, V1..V28, Amount
        x = [float(v) for v in req.features]
        if len(x) != 30:
            raise ValueError("Expected 30 features")
        prob = float(PIPELINE.predict_proba([x])[0, 1])
        pred = int(prob >= THRESHOLD)
        return PredictResponse(prediction=pred, probability=prob)
    except Exception as e:
        logger.exception("Prediction error")
        raise HTTPException(status_code=400, detail=str(e))
