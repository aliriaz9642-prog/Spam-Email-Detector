"""Tests for SpamShield AI pipeline."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

import api.app as api_app
from src.data_preprocessing import PreprocessingConfig, TextPreprocessor
from src.feature_engineering import HandcraftedConfig, HandcraftedFeatureExtractor


class DummyModel:
    """Simple model mock for API tests."""

    def predict_proba(self, X):
        probs = []
        for text in X:
            if "free" in text.lower():
                probs.append([0.1, 0.9])
            else:
                probs.append([0.9, 0.1])
        return np.array(probs)


def test_preprocessor_handles_basic_text() -> None:
    """Ensure preprocessing steps apply without errors."""
    config = PreprocessingConfig(
        min_word_freq=1,
        url_token="[URL]",
        email_token="[EMAIL]",
        number_token="[NUMBER]",
        max_text_length=1000,
    )
    preprocessor = TextPreprocessor(config)
    transformed = preprocessor.fit_transform(["Hello WORLD!!! Visit http://example.com"])
    assert isinstance(transformed[0], str)


def test_preprocessor_edge_cases() -> None:
    """Test edge cases for preprocessing."""
    config = PreprocessingConfig(
        min_word_freq=1,
        url_token="[URL]",
        email_token="[EMAIL]",
        number_token="[NUMBER]",
        max_text_length=1000,
    )
    preprocessor = TextPreprocessor(config)
    texts = ["", "A" * 5000, "こんにちは 世界"]
    transformed = preprocessor.fit_transform(texts)
    assert len(transformed) == 3


def test_handcrafted_features_shape() -> None:
    """Validate handcrafted feature matrix shape."""
    config = HandcraftedConfig(
        financial_keywords=["free"],
        spam_trigger_words=["free", "win"],
    )
    extractor = HandcraftedFeatureExtractor(config)
    features = extractor.transform(["Free money now!", "Hello friend"])
    assert features.shape == (2, 10)


def test_api_predict_endpoint() -> None:
    """Test API /predict endpoint."""
    api_app.MODEL = DummyModel()
    client = TestClient(api_app.app)
    response = client.post("/predict", json={"text": "free prize now"})
    assert response.status_code == 200
    assert response.json()["label"] in {"spam", "ham"}


def test_api_batch_endpoint() -> None:
    """Test API /batch_predict endpoint."""
    api_app.MODEL = DummyModel()
    client = TestClient(api_app.app)
    response = client.post("/batch_predict", json={"texts": ["hello", "free money"]})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2
