"""Model training utilities for SpamShield AI."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .data_preprocessing import load_yaml_config
from .feature_engineering import build_feature_union

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for model training."""

    cv_folds: int
    test_size: float
    scoring: str
    n_jobs: int
    max_iter: int
    random_state: int
    random_search_iter: int


def build_training_config(config: dict) -> TrainingConfig:
    """Build TrainingConfig from dict."""
    section = config["model_training"]
    return TrainingConfig(
        cv_folds=int(section["cv_folds"]),
        test_size=float(section["test_size"]),
        scoring=str(section["scoring"]),
        n_jobs=int(section["n_jobs"]),
        max_iter=int(section["max_iter"]),
        random_state=int(config["project"]["random_state"]),
        random_search_iter=int(section["random_search_iter"]),
    )


def _densify_matrix(matrix: np.ndarray) -> np.ndarray:
    """Convert sparse matrix to dense array."""
    return matrix.toarray() if hasattr(matrix, "toarray") else matrix


def build_model_candidates(config: TrainingConfig) -> Dict[str, Tuple[BaseEstimator, dict, bool]]:
    """Build model candidates with parameter grids and search type."""
    models: Dict[str, Tuple[BaseEstimator, dict, bool]] = {
        "naive_bayes": (
            MultinomialNB(),
            {"model__alpha": [0.1, 0.5, 1.0]},
            False,
        ),
        "logistic_regression": (
            LogisticRegression(max_iter=config.max_iter, n_jobs=config.n_jobs),
            {"model__C": [0.1, 1.0, 10.0]},
            False,
        ),
        "svc_rbf": (
            SVC(probability=True),
            {"model__C": [1.0, 10.0], "model__gamma": ["scale", "auto"]},
            True,
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=200, random_state=config.random_state),
            {"model__max_depth": [None, 10, 20], "model__min_samples_split": [2, 5]},
            True,
        ),
        "xgboost": (
            XGBClassifier(
                random_state=config.random_state,
                eval_metric="logloss",
                use_label_encoder=False,
            ),
            {"model__max_depth": [3, 5], "model__learning_rate": [0.05, 0.1]},
            True,
        ),
        "lightgbm": (
            LGBMClassifier(random_state=config.random_state),
            {"model__num_leaves": [31, 63], "model__learning_rate": [0.05, 0.1]},
            True,
        ),
    }
    return models


def train_all_models(
    df: pd.DataFrame,
    config_path: str,
) -> Tuple[Dict[str, BaseEstimator], pd.DataFrame]:
    config = load_yaml_config(config_path)
    training_config = build_training_config(config)

    X = df["text"].values
    y = (df["label"].values == "spam").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=training_config.test_size, stratify=y, random_state=training_config.random_state
    )

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english')),
        ('model', LogisticRegression())
    ])

    LOGGER.info("Training robust baseline model...")
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    f1 = f1_score(y_test, y_pred)
    LOGGER.info("Baseline F1 score: %.4f", f1)

    trained_models = {"logistic_regression": pipeline}
    results_df = pd.DataFrame([{"model": "logistic_regression", "f1": f1}])

    best_model_path = Path(config["paths"]["best_model_path"])
    best_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, best_model_path)
    LOGGER.info("Saved best model to %s", best_model_path)

    return trained_models, results_df
