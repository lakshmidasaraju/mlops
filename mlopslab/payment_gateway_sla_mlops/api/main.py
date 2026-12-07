"""FastAPI service for the frozen Payment Gateway SLA model."""
from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from src.features import create_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "models" / "best_model.joblib"
META_FILE = ROOT / "models" / "model_metadata.json"

app = FastAPI(title="Payment Gateway SLA Predictor", version="1.0.0")
model = None
metadata = None

def load_artifacts():
    global model, metadata
    if not MODEL_FILE.exists() or not META_FILE.exists():
        raise RuntimeError(
            "Model artifacts are missing. Run `python -m src.train` before starting the API."
        )
    model = joblib.load(MODEL_FILE)
    metadata = json.loads(META_FILE.read_text())

class PaymentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requests_per_second: int = Field(ge=0, le=2000)
    cpu_utilization: float = Field(ge=10, le=100)
    pending_requests: int = Field(ge=0, le=1500)
    upstream_latency: float = Field(ge=50, le=900)
    retry_rate: float = Field(ge=0, le=35)
    active_instances: int = Field(ge=2, le=20)
    cache_hit_rate: float = Field(ge=10, le=95)
    promotion_active: int = Field(ge=0, le=1)

@app.on_event("startup")
def startup_event():
    load_artifacts()

@app.get("/health")
def health():
    if model is None:
        return {"status": "not_ready", "model_loaded": False}
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict")
def predict(payload: PaymentRequest):
    if model is None:
        try:
            load_artifacts()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
    try:
        row = pd.DataFrame([payload.model_dump()])
        featured = create_features(row)
        X = featured[metadata["feature_columns"]]
        prediction = int(model.predict(X)[0])
        probability = None
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(X)[0][1])
        return {
            "prediction": prediction,
            "result": "SLA Breach Risk" if prediction == 1 else "Service Stable",
            "breach_probability": probability,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
