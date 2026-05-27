"""
api/serve.py
─────────────
FastAPI REST endpoint for serving match-outcome predictions.

Demonstrates:
  - Production model serving pattern
  - Pydantic input/output validation
  - Health check + /metrics endpoint
  - Async request handling

Run locally:
    uvicorn api.serve:app --reload --port 8000

Docker:
    docker-compose up api
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel, Field, field_validator

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="FootballFlow Prediction API",
    description="Match outcome probability predictions using ML",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ── Model loading (lazy, at startup) ──────────────────────────────────────────

_model = None
_feature_meta: dict = {}
_request_count = 0
_start_time = time.time()


def get_model():
    global _model, _feature_meta
    if _model is None:
        model_path = Path("models/best_model.joblib")
        meta_path  = Path("models/feature_meta.json")

        if not model_path.exists():
            raise RuntimeError(
                "Model not found. Run: python -m ml.experiment"
            )
        _model        = joblib.load(model_path)
        _feature_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        logger.info(f"Model loaded: {_feature_meta.get('best_model', 'unknown')}")
    return _model


@app.on_event("startup")
async def startup_event():
    try:
        get_model()
    except RuntimeError as e:
        logger.warning(f"Startup model load failed: {e} — will retry on first request")


# ── Request / Response schemas ────────────────────────────────────────────────


class PredictionRequest(BaseModel):
    """Features for a single upcoming match."""

    home_form_pts: Annotated[float, Field(ge=0, le=3, description="Home team avg points (last 5)")]
    home_form_gf:  Annotated[float, Field(ge=0, description="Home team avg goals scored (last 5)")]
    home_form_ga:  Annotated[float, Field(ge=0, description="Home team avg goals conceded (last 5)")]
    away_form_pts: Annotated[float, Field(ge=0, le=3)]
    away_form_gf:  Annotated[float, Field(ge=0)]
    away_form_ga:  Annotated[float, Field(ge=0)]
    form_pts_diff: float
    form_gf_diff:  float
    h2h_home_win_rate: Annotated[float, Field(ge=0, le=1)]
    h2h_total_games:   Annotated[int, Field(ge=0)]
    home_days_rest:    Annotated[int, Field(ge=0, le=30)]
    away_days_rest:    Annotated[int, Field(ge=0, le=30)]
    season_stage:      Annotated[int, Field(ge=0, le=2)]
    matchday:          Annotated[int, Field(ge=1, le=38)]

    model_config = {"json_schema_extra": {
        "example": {
            "home_form_pts": 2.2,
            "home_form_gf": 2.0,
            "home_form_ga": 0.8,
            "away_form_pts": 1.4,
            "away_form_gf": 1.2,
            "away_form_ga": 1.4,
            "form_pts_diff": 0.8,
            "form_gf_diff": 0.8,
            "h2h_home_win_rate": 0.6,
            "h2h_total_games": 10,
            "home_days_rest": 7,
            "away_days_rest": 4,
            "season_stage": 1,
            "matchday": 20,
        }
    }}


class PredictionResponse(BaseModel):
    predicted_outcome: str
    probabilities: dict[str, float]
    confidence: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    uptime_seconds: float
    requests_served: int
    model_loaded: bool
    model_name: str | None


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Kubernetes/Docker liveness probe endpoint."""
    return HealthResponse(
        status="ok",
        uptime_seconds=round(time.time() - _start_time, 1),
        requests_served=_request_count,
        model_loaded=_model is not None,
        model_name=_feature_meta.get("best_model"),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Predict match outcome probabilities.

    Returns probabilities for: Home Win / Draw / Away Win
    """
    global _request_count
    _request_count += 1

    model = get_model()
    feature_order = _feature_meta.get("feature_cols", list(request.model_fields.keys()))

    # Build feature vector in training order
    feature_vector = np.array(
        [[getattr(request, col) for col in feature_order]],
        dtype=np.float32,
    )

    try:
        proba = model.predict_proba(feature_vector)[0]
        pred_idx = int(np.argmax(proba))
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

    label_map = {
        "0": "Home Win",
        "1": "Draw",
        "2": "Away Win",
    }

    return PredictionResponse(
        predicted_outcome=label_map[str(pred_idx)],
        probabilities={
            "home_win": round(float(proba[0]), 3),
            "draw":     round(float(proba[1]), 3),
            "away_win": round(float(proba[2]), 3),
        },
        confidence=round(float(proba[pred_idx]), 3),
        model_version=_feature_meta.get("best_model", "unknown"),
    )


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(requests: list[PredictionRequest]):
    """Batch prediction endpoint — up to 50 matches at once."""
    if len(requests) > 50:
        raise HTTPException(status_code=400, detail="Max 50 matches per batch")

    return [predict(r) for r in requests]


@app.get("/model/info")
def model_info():
    """Return metadata about the currently loaded model."""
    return _feature_meta


@app.get("/")
def root():
    return {
        "service": "FootballFlow Prediction API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }
