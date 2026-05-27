"""
tests/ml/test_api.py
─────────────────────
Tests for the FastAPI prediction endpoint.
Uses httpx TestClient — no real server or model needed.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.serve import app

client = TestClient(app)

VALID_PAYLOAD = {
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


def make_mock_model(proba: list[float] | None = None):
    """Create a mock sklearn pipeline."""
    proba = proba or [0.55, 0.25, 0.20]
    mock = MagicMock()
    mock.predict.return_value = np.array([0])
    mock.predict_proba.return_value = np.array([proba])
    return mock


# ── Health ────────────────────────────────────────────────────────────────────


def test_health_returns_200():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "uptime_seconds" in data
    assert "requests_served" in data


def test_root_returns_links():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "docs" in data
    assert "predict" in data


# ── Predictions ───────────────────────────────────────────────────────────────


@patch("api.serve.get_model")
def test_predict_returns_valid_response(mock_get_model):
    mock_get_model.return_value = make_mock_model([0.55, 0.25, 0.20])

    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200

    data = response.json()
    assert "predicted_outcome" in data
    assert "probabilities" in data
    assert "confidence" in data

    probs = data["probabilities"]
    assert set(probs.keys()) == {"home_win", "draw", "away_win"}
    # Probabilities should sum to ~1.0
    assert abs(sum(probs.values()) - 1.0) < 0.01


@patch("api.serve.get_model")
def test_predict_home_win_outcome(mock_get_model):
    mock_get_model.return_value = make_mock_model([0.70, 0.20, 0.10])
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.json()["predicted_outcome"] == "Home Win"


@patch("api.serve.get_model")
def test_predict_away_win_outcome(mock_get_model):
    mock_get_model.return_value = make_mock_model([0.15, 0.20, 0.65])
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.json()["predicted_outcome"] == "Away Win"


@patch("api.serve.get_model")
def test_predict_draw_outcome(mock_get_model):
    mock_get_model.return_value = make_mock_model([0.25, 0.50, 0.25])
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.json()["predicted_outcome"] == "Draw"


# ── Validation ────────────────────────────────────────────────────────────────


def test_predict_rejects_invalid_form_pts():
    """home_form_pts must be between 0 and 3."""
    bad_payload = {**VALID_PAYLOAD, "home_form_pts": 5.0}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_rejects_invalid_season_stage():
    """season_stage must be 0, 1, or 2."""
    bad_payload = {**VALID_PAYLOAD, "season_stage": 5}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_rejects_missing_field():
    bad_payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "matchday"}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


# ── Batch ─────────────────────────────────────────────────────────────────────


@patch("api.serve.get_model")
def test_predict_batch(mock_get_model):
    mock_get_model.return_value = make_mock_model()
    response = client.post("/predict/batch", json=[VALID_PAYLOAD, VALID_PAYLOAD])
    assert response.status_code == 200
    assert len(response.json()) == 2


@patch("api.serve.get_model")
def test_predict_batch_too_large(mock_get_model):
    mock_get_model.return_value = make_mock_model()
    batch = [VALID_PAYLOAD] * 51
    response = client.post("/predict/batch", json=batch)
    assert response.status_code == 400
