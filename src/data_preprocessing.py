"""Data preprocessing utilities for SpamShield AI."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import nltk
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import spacy
import yaml
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from wordcloud import WordCloud

LOGGER = logging.getLogger(__name__)

URL_PATTERN = re.compile(
    r"((http|https)://\S+)|(\bwww\.\S+)", re.IGNORECASE | re.MULTILINE
)
EMAIL_PATTERN = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"\b\d+(\.\d+)?\b")
PUNCT_PATTERN = re.compile(r"[^\w\s\[\]]", re.UNICODE)
WHITESPACE_PATTERN = re.compile(r"\s+")


def load_yaml_config(config_path: str | Path) -> dict:
    """Load YAML config from path."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_nltk_resources() -> None:
    """Ensure NLTK resources are available."""
    try:
        _ = stopwords.words("english")
    except LookupError:  # pragma: no cover - download side effect
        nltk.download("stopwords")


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for preprocessing pipeline."""

    min_word_freq: int
    url_token: str
    email_token: str
    number_token: str
    max_text_length: int


def build_preprocessing_config(config: dict) -> PreprocessingConfig:
    """Build PreprocessingConfig from dict."""
    section = config["preprocessing"]
    return PreprocessingConfig(
        min_word_freq=int(section["min_word_freq"]),
        url_token=str(section["url_token"]),
        email_token=str(section["email_token"]),
        number_token=str(section["number_token"]),
        max_text_length=int(section["max_text_length"]),
    )


def load_uci_sms_dataset(path: str | Path) -> pd.DataFrame:
    """Load UCI SMS Spam Collection dataset."""
    data = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split("\t", maxsplit=1)
            if len(parts) != 2:
                continue
            label, text = parts
            data.append({"label": label, "text": text})
    df = pd.DataFrame(data)
    LOGGER.info("Loaded UCI SMS dataset with %s rows", len(df))
    return df


def load_enron_dataset(directory: str | Path, max_files: Optional[int] = None) -> pd.DataFrame:
    """Load Enron dataset from directory of emails."""
    directory_path = Path(directory)
    records = []
    count = 0
    for file_path in directory_path.rglob("*"):
        if file_path.is_file():
            try:
                content = file_path.read_text(encoding="latin-1", errors="ignore")
            except OSError:
                continue
            label = "ham"
            if "spam" in file_path.parts:
                label = "spam"
            records.append({"label": label, "text": content})
            count += 1
            if max_files is not None and count >= max_files:
                break
    df = pd.DataFrame(records)
    LOGGER.info("Loaded Enron dataset with %s rows", len(df))
    return df


def merge_datasets(uci_df: pd.DataFrame, enron_df: pd.DataFrame) -> pd.DataFrame:
    """Merge datasets and normalize labels."""
    df = pd.concat([uci_df, enron_df], ignore_index=True)
    df["label"] = df["label"].str.lower()
    df = df[df["label"].isin(["spam", "ham"])]
    df = df.dropna(subset=["text"])
    df = df.drop_duplicates(subset=["text"])
    LOGGER.info("Merged dataset size: %s", len(df))
    return df


def add_text_length(df: pd.DataFrame) -> pd.DataFrame:
    """Add text length feature."""
    df = df.copy()
    df["text_length"] = df["text"].str.len()
    return df


def split_features_labels(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Split features and labels."""
    return df["text"], df["label"]


def ensure_figure_dir(directory: str | Path) -> Path:
    """Ensure figure directory exists."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_class_distribution(df: pd.DataFrame, figure_dir: str | Path) -> Path:
    """Plot class distribution."""
    fig_path = ensure_figure_dir(figure_dir) / "class_distribution.png"
    plt.figure(figsize=(8, 5))
    sns.countplot(x="label", data=df, palette="Set2")
    plt.title("Spam vs Ham Distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    return fig_path


def plot_length_distribution(df: pd.DataFrame, figure_dir: str | Path) -> Path:
    """Plot text length distribution."""
    fig_path = ensure_figure_dir(figure_dir) / "length_distribution.png"
    plt.figure(figsize=(8, 5))
    sns.histplot(df["text_length"], bins=50, kde=True, color="steelblue")
    plt.title("Email Length Distribution")
    plt.xlabel("Length (characters)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    return fig_path


def plot_top_words(df: pd.DataFrame, figure_dir: str | Path, top_n: int = 30) -> Path:
    """Plot top words for spam vs ham."""
    fig_path = ensure_figure_dir(figure_dir) / "top_words_spam_ham.png"
    vectorizer = CountVectorizer(stop_words="english", max_features=2000)
    transformed = vectorizer.fit_transform(df["text"])
    words = vectorizer.get_feature_names_out()
    counts = transformed.toarray()
    df_counts = pd.DataFrame(counts, columns=words)
    df_counts["label"] = df["label"].values

    spam_counts = df_counts[df_counts["label"] == "spam"].drop(columns=["label"]).sum()
    ham_counts = df_counts[df_counts["label"] == "ham"].drop(columns=["label"]).sum()

    spam_top = spam_counts.sort_values(ascending=False).head(top_n)
    ham_top = ham_counts.sort_values(ascending=False).head(top_n)

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    sns.barplot(x=spam_top.values, y=spam_top.index, color="salmon")
    plt.title("Top Spam Words")
    plt.xlabel("Count")
    plt.ylabel("Word")

    plt.subplot(1, 2, 2)
    sns.barplot(x=ham_top.values, y=ham_top.index, color="seagreen")
    plt.title("Top Ham Words")
    plt.xlabel("Count")
    plt.ylabel("Word")

    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    return fig_path


def plot_wordcloud(df: pd.DataFrame, label: str, figure_dir: str | Path) -> Path:
    """Plot wordcloud for a given label."""
    fig_path = ensure_figure_dir(figure_dir) / f"wordcloud_{label}.png"
    text = " ".join(df[df["label"] == label]["text"].tolist())
    cloud = WordCloud(width=800, height=400, background_color="white").generate(text)
    plt.figure(figsize=(10, 5))
    plt.imshow(cloud, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"WordCloud - {label.title()}")
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    return fig_path


def plot_feature_correlation(df: pd.DataFrame, figure_dir: str | Path) -> Path:
    """Plot correlation heatmap of basic features."""
    fig_path = ensure_figure_dir(figure_dir) / "feature_correlation.png"
    numeric_df = df.select_dtypes(include=["number"])
    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    return fig_path


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Text preprocessing pipeline for spam detection."""

    def __init__(
        self,
        config: PreprocessingConfig,
        spacy_model: str = "en_core_web_sm",
    ) -> None:
        """Initialize the text preprocessor."""
        self.config = config
        self.spacy_model = spacy_model
        self._nlp: Optional[spacy.language.Language] = None
        self._rare_words: set[str] = set()
        ensure_nltk_resources()
        self._stopwords = set(stopwords.words("english"))

    def fit(self, X: Sequence[str], y: Optional[Sequence[int]] = None) -> "TextPreprocessor":
        """Fit on text corpus to build rare-word list."""
        tokens = []
        for text in X:
            cleaned = self._basic_clean(text)
            tokens.extend(self._tokenize_and_lemmatize(cleaned, apply_rare_filter=False))
        freq = {}
        for token in tokens:
            freq[token] = freq.get(token, 0) + 1
        self._rare_words = {
            token for token, count in freq.items() if count < self.config.min_word_freq
        }
        LOGGER.info("Rare words computed: %s", len(self._rare_words))
        return self

    def transform(self, X: Sequence[str]) -> List[str]:
        """Transform text corpus into cleaned strings."""
        transformed = []
        for text in X:
            cleaned = self._basic_clean(text)
            tokens = self._tokenize_and_lemmatize(cleaned, apply_rare_filter=True)
            transformed.append(" ".join(tokens))
        return transformed

    def fit_transform(
        self, X: Sequence[str], y: Optional[Sequence[int]] = None
    ) -> List[str]:
        """Fit and transform text corpus."""
        return self.fit(X, y).transform(X)

    def _get_nlp(self) -> spacy.language.Language:
        """Load SpaCy model lazily."""
        if self._nlp is None:
            self._nlp = spacy.load(self.spacy_model, disable=["ner", "parser"])
        return self._nlp

    def _basic_clean(self, text: str) -> str:
        """Apply basic cleaning steps."""
        if not isinstance(text, str):
            text = json.dumps(text)
        text = text[: self.config.max_text_length]
        text = text.lower()
        text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
        text = URL_PATTERN.sub(self.config.url_token, text)
        text = EMAIL_PATTERN.sub(self.config.email_token, text)
        text = NUMBER_PATTERN.sub(self.config.number_token, text)
        text = PUNCT_PATTERN.sub(" ", text)
        text = WHITESPACE_PATTERN.sub(" ", text).strip()
        return text

    def _tokenize_and_lemmatize(self, text: str, apply_rare_filter: bool) -> List[str]:
        """Tokenize, remove stopwords, lemmatize, and optionally remove rare words."""
        nlp = self._get_nlp()
        doc = nlp(text)
        tokens = []
        for token in doc:
            lemma = token.lemma_.strip()
            if not lemma or lemma in self._stopwords:
                continue
            if apply_rare_filter and lemma in self._rare_words:
                continue
            tokens.append(lemma)
        return tokens
