"""Model evaluation utilities for SpamShield AI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import learning_curve

from .data_preprocessing import load_yaml_config

LOGGER = logging.getLogger(__name__)


def ensure_figure_dir(directory: str | Path) -> Path:
    """Ensure figure directory exists."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def evaluate_model(
    model: BaseEstimator,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """Compute evaluation metrics for a model."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": (2 * precision_score(y_test, y_pred, zero_division=0) * recall_score(y_test, y_pred, zero_division=0))
        / max(precision_score(y_test, y_pred, zero_division=0) + recall_score(y_test, y_pred, zero_division=0), 1e-9),
    }
    if y_prob is not None:
        metrics["roc_auc"] = roc_auc_score(y_test, y_prob)
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    figure_dir: str | Path,
    model_name: str,
) -> Path:
    """Plot confusion matrix heatmap."""
    fig_path = ensure_figure_dir(figure_dir) / f"confusion_matrix_{model_name}.png"
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    return fig_path


def plot_roc_curves(
    models: Dict[str, BaseEstimator],
    X_test: np.ndarray,
    y_test: np.ndarray,
    figure_dir: str | Path,
) -> Path:
    """Plot ROC curves for all models."""
    fig_path = ensure_figure_dir(figure_dir) / "roc_curves.png"
    plt.figure(figsize=(8, 6))
    for name, model in models.items():
        if not hasattr(model, "predict_proba"):
            continue
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.title("ROC Curves")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    return fig_path


def plot_precision_recall_curves(
    models: Dict[str, BaseEstimator],
    X_test: np.ndarray,
    y_test: np.ndarray,
    figure_dir: str | Path,
) -> Path:
    """Plot precision-recall curves for all models."""
    fig_path = ensure_figure_dir(figure_dir) / "precision_recall_curves.png"
    plt.figure(figsize=(8, 6))
    for name, model in models.items():
        if not hasattr(model, "predict_proba"):
            continue
        y_prob = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        plt.plot(recall, precision, label=name)
    plt.title("Precision-Recall Curves")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    return fig_path


def plot_learning_curve(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    figure_dir: str | Path,
    model_name: str,
) -> Path:
    """Plot learning curve for a model."""
    fig_path = ensure_figure_dir(figure_dir) / f"learning_curve_{model_name}.png"
    train_sizes, train_scores, test_scores = learning_curve(
        model,
        X,
        y,
        cv=5,
        scoring="f1",
        n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 5),
    )
    plt.figure(figsize=(8, 6))
    plt.plot(train_sizes, train_scores.mean(axis=1), "o-", label="Train")
    plt.plot(train_sizes, test_scores.mean(axis=1), "o-", label="Validation")
    plt.title(f"Learning Curve - {model_name}")
    plt.xlabel("Training Size")
    plt.ylabel("F1 Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    return fig_path


def build_evaluation_report(
    models: Dict[str, BaseEstimator],
    X_test: np.ndarray,
    y_test: np.ndarray,
    figure_dir: str | Path,
) -> pd.DataFrame:
    """Build evaluation report for all models."""
    rows = []
    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test)
        metrics["model"] = name
        rows.append(metrics)
        y_pred = model.predict(X_test)
        plot_confusion_matrix(y_test, y_pred, figure_dir, name)
        LOGGER.info("Classification report for %s:\\n%s", name, classification_report(y_test, y_pred))
    report_df = pd.DataFrame(rows).sort_values(by="f1", ascending=False)
    return report_df


def compute_feature_importance(
    model: BaseEstimator,
    feature_names: List[str],
    top_n: int = 20,
) -> pd.DataFrame:
    """Compute top feature importances for linear or tree models."""
    if hasattr(model, "coef_"):
        importances = np.abs(model.coef_).ravel()
    elif hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        return pd.DataFrame(columns=["feature", "importance"])
    idx = np.argsort(importances)[::-1][:top_n]
    return pd.DataFrame(
        {"feature": [feature_names[i] for i in idx], "importance": importances[idx]}
    )


def compute_shap_summary(
    model: BaseEstimator,
    X_sample: np.ndarray,
    feature_names: List[str],
    figure_dir: str | Path,
) -> Path:
    """Compute SHAP summary plot."""
    fig_path = ensure_figure_dir(figure_dir) / "shap_summary.png"
    explainer = shap.Explainer(model, X_sample)
    shap_values = explainer(X_sample)
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    return fig_path


def extract_feature_names(feature_union) -> List[str]:
    """Extract feature names from a FeatureUnion."""
    feature_names: List[str] = []
    for name, transformer in feature_union.transformer_list:
        if hasattr(transformer, "named_steps"):
            last_step = list(transformer.named_steps.values())[-1]
            if hasattr(last_step, "get_feature_names_out"):
                names = last_step.get_feature_names_out()
                feature_names.extend([f"{name}__{n}" for n in names])
            else:
                feature_names.extend([f"{name}__feature_{i}" for i in range(10)])
        else:
            feature_names.extend([f"{name}__feature_{i}" for i in range(10)])
    return feature_names
