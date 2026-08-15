"""FastAPI service exposing the defect classifier for in-line deployment.

Endpoints:
    GET  /health          liveness and model-loaded status
    GET  /classes         the defect classes the model can predict
    POST /predict         classify an uploaded surface image

The service loads the model once at startup. If no trained model exists, it
trains a quick one on synthetic data so the endpoint is always demonstrable -
useful for reviewers running the container cold.
"""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from src.dataset import DEFECT_CLASSES
from src.inference import DefectClassifier

MODEL_PATH = Path("artifacts/model.pt")

_classifier: DefectClassifier | None = None


def _load_or_train() -> DefectClassifier:
    """Load the model, training a synthetic-data model first if absent."""
    if not MODEL_PATH.exists():
        from src.train import TrainConfig, train

        train(TrainConfig(epochs=3))
    return DefectClassifier(MODEL_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup and hold it for the app lifetime."""
    global _classifier
    _classifier = _load_or_train()
    yield


app = FastAPI(
    title="Surface Defect Detection API",
    description="In-line surface defect classification for series production.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _classifier is not None}


@app.get("/classes")
def classes() -> dict:
    return {"classes": DEFECT_CLASSES}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if _classifier is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content))
    except Exception as exc:  # noqa: BLE001 - surface a clean 400 to the client
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    result = _classifier.predict(image)
    return {
        "label": result.label,
        "confidence": round(result.confidence, 4),
        "latency_ms": round(result.latency_ms, 2),
        "probabilities": {k: round(v, 4) for k, v in result.probabilities.items()},
    }
