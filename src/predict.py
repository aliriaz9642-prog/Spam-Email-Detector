"""Prediction entrypoints for SpamShield AI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np

from .data_preprocessing import load_yaml_config

LOGGER = logging.getLogger(__name__)


def load_model(config_path: str) -> object:
    """Load the best model from disk."""
    config = load_yaml_config(config_path)
    model_path = Path(config["paths"]["best_model_path"])
    model = joblib.load(model_path)
    LOGGER.info("Loaded model from %s", model_path)
    return model


def predict_single(model: object, text: str) -> Tuple[str, float]:
    """Predict spam/ham for a single email."""
    proba = model.predict_proba([text])[0]
    label = "spam" if np.argmax(proba) == 1 else "ham"
    confidence = float(np.max(proba))
    return label, confidence


def predict_batch(model: object, texts: List[str]) -> List[Dict[str, float | str]]:
    """Predict spam/ham for a batch of emails."""
    probabilities = model.predict_proba(texts)
    results = []
    for prob in probabilities:
        label = "spam" if np.argmax(prob) == 1 else "ham"
        results.append({"label": label, "confidence": float(np.max(prob))})
    return results
