"""Feature engineering utilities for SpamShield AI."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from .data_preprocessing import PreprocessingConfig, TextPreprocessor, load_yaml_config

LOGGER = logging.getLogger(__name__)

URL_PATTERN = re.compile(r"((http|https)://\S+)|(\bwww\.\S+)", re.IGNORECASE)
SPECIAL_CHAR_PATTERN = re.compile(r"[^\w\s]")
SENTENCE_PATTERN = re.compile(r"[.!?]+")


@dataclass(frozen=True)
class HandcraftedConfig:
    """Configuration for handcrafted features."""

    financial_keywords: List[str]
    spam_trigger_words: List[str]


def build_handcrafted_config(config: dict) -> HandcraftedConfig:
    """Build HandcraftedConfig from dict."""
    section = config["feature_engineering"]["handcrafted"]
    return HandcraftedConfig(
        financial_keywords=list(section["financial_keywords"]),
        spam_trigger_words=list(section["spam_trigger_words"]),
    )


class HandcraftedFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract handcrafted features from email text."""

    def __init__(self, config: HandcraftedConfig) -> None:
        """Initialize handcrafted feature extractor."""
        self.config = config
        self._financial_set = set(word.lower() for word in config.financial_keywords)
        self._spam_set = set(word.lower() for word in config.spam_trigger_words)

    def fit(self, X: Sequence[str], y: Sequence[int] | None = None) -> "HandcraftedFeatureExtractor":
        """Fit method (no-op)."""
        return self

    def transform(self, X: Sequence[str]) -> np.ndarray:
        """Transform text corpus into handcrafted feature matrix."""
        features = [self._extract_features(text) for text in X]
        return np.array(features, dtype=np.float32)

    def _extract_features(self, text: str) -> List[float]:
        """Extract features for a single email."""
        if not isinstance(text, str):
            text = str(text)
        length = len(text)
        words = [word for word in re.findall(r"\b\w+\b", text)]
        word_count = len(words)
        sentence_count = len(SENTENCE_PATTERN.findall(text)) or 1
        avg_word_length = (sum(len(word) for word in words) / word_count) if word_count else 0.0
        uppercase_words = [word for word in words if word.isupper()]
        uppercase_ratio = (len(uppercase_words) / word_count) if word_count else 0.0
        exclamation_count = text.count("!")
        url_count = len(URL_PATTERN.findall(text))
        special_char_count = len(SPECIAL_CHAR_PATTERN.findall(text))
        lower_words = [word.lower() for word in words]
        financial_hits = sum(1 for word in lower_words if word in self._financial_set)
        spam_score = sum(1 for word in lower_words if word in self._spam_set)
        return [
            float(length),
            float(word_count),
            float(sentence_count),
            float(avg_word_length),
            float(uppercase_ratio),
            float(exclamation_count),
            float(url_count),
            float(special_char_count),
            float(financial_hits),
            float(spam_score),
        ]


def build_feature_union(config_path: str) -> FeatureUnion:
    """Build unified feature union from config file."""
    config = load_yaml_config(config_path)
    preprocessing_config = PreprocessingConfig(
        min_word_freq=config["preprocessing"]["min_word_freq"],
        url_token=config["preprocessing"]["url_token"],
        email_token=config["preprocessing"]["email_token"],
        number_token=config["preprocessing"]["number_token"],
        max_text_length=config["preprocessing"]["max_text_length"],
    )
    handcrafted_config = build_handcrafted_config(config)
    tfidf_cfg = config["feature_engineering"]["tfidf"]
    bow_cfg = config["feature_engineering"]["bow"]
    char_cfg = config["feature_engineering"]["char_ngrams"]

    text_preprocessor = TextPreprocessor(preprocessing_config)

    tfidf_pipeline = Pipeline(
        steps=[
            ("preprocess", text_preprocessor),
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=tfidf_cfg["max_features"],
                    ngram_range=tuple(tfidf_cfg["ngram_range"]),
                ),
            ),
        ]
    )

    bow_pipeline = Pipeline(
        steps=[
            ("preprocess", text_preprocessor),
            (
                "bow",
                CountVectorizer(
                    max_features=bow_cfg["max_features"],
                    ngram_range=tuple(bow_cfg["ngram_range"]),
                ),
            ),
        ]
    )

    char_pipeline = Pipeline(
        steps=[
            ("preprocess", text_preprocessor),
            (
                "char_ngrams",
                CountVectorizer(
                    analyzer="char",
                    max_features=char_cfg["max_features"],
                    ngram_range=tuple(char_cfg["ngram_range"]),
                ),
            ),
        ]
    )

    handcrafted_pipeline = Pipeline(
        steps=[
            ("handcrafted", HandcraftedFeatureExtractor(handcrafted_config)),
        ]
    )

    union = FeatureUnion(
        transformer_list=[
            ("tfidf", tfidf_pipeline),
            ("bow", bow_pipeline),
            ("char_ngrams", char_pipeline),
            ("handcrafted", handcrafted_pipeline),
        ]
    )
    LOGGER.info("Feature union built with TF-IDF, BoW, char ngrams, handcrafted")
    return union
