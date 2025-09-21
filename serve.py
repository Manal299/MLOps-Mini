import json
from pathlib import Path
from typing import List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path("models/model.joblib")
META_PATH  = Path("models/meta.json")

app = FastAPI(title="MLOps Skeleton", version="0.1.0")

class PredictRequest(BaseModel):
    features: List[float]

class PredictResponse(BaseModel):
    proba: float
    label: int

def load_assets():
    if not (MODEL_PATH.exists() and META_PATH.exists()):
        raise RuntimeError("Run `python train.py` first.")
    return joblib.load(MODEL_PATH), json.loads(META_PATH.read_text())

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model, meta = load_assets()
    n = len(meta.get("feature_names", []))
    if len(req.features) != n:
        raise HTTPException(status_code=400, detail=f"Expected {n} features, got {len(req.features)}")
    X = np.array(req.features, dtype=float).reshape(1, -1)
    proba = float(model.predict_proba(X)[0, 1])
    return {"proba": proba, "label": int(proba >= 0.5)}