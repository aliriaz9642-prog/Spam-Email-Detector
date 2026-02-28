"""FastAPI application for SpamShield AI."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.data_preprocessing import load_yaml_config
from src.predict import load_model, predict_batch, predict_single

LOGGER = logging.getLogger(__name__)

app = FastAPI(title="SpamShield AI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
CONFIG_PATH = str(Path(__file__).resolve().parents[1] / "config.yaml")
MODEL = None


class PredictRequest(BaseModel):
    """Request payload for single prediction."""

    text: str = Field(..., min_length=1, max_length=100000)


class BatchPredictRequest(BaseModel):
    """Request payload for batch predictions."""

    texts: List[str] = Field(..., min_items=1)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Measure response time and log requests."""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = f"{process_time:.4f}"
    LOGGER.info("%s %s completed in %.4fs", request.method, request.url.path, process_time)
    return response


@app.on_event("startup")
def load_model_on_startup() -> None:
    """Load model on application startup."""
    global MODEL
    MODEL = load_model(CONFIG_PATH)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    """Render the frontend UI."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
def health_check() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/model_info")
def model_info() -> dict:
    """Return model metadata."""
    config = load_yaml_config(CONFIG_PATH)
    return {
        "name": config["project"]["name"],
        "version": config["project"]["version"],
        "training_date": config["project"]["training_date"],
    }


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    """Predict spam/ham for a single email."""
    if MODEL is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    label, confidence = predict_single(MODEL, request.text)
    return {"label": label, "confidence": confidence}


@app.post("/batch_predict")
def batch_predict(request: BatchPredictRequest) -> dict:
    """Predict spam/ham for a batch of emails."""
    if MODEL is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    results = predict_batch(MODEL, request.texts)
    return {"predictions": results}
