from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ticket_triage_mlops.features import build_feature_frame

NUMERIC_FEATURES = [
    "word_count",
    "char_count",
    "has_technical_terms",
    "has_billing_terms",
    "priority_score",
    "customer_tier_score",
]
CATEGORICAL_FEATURES = ["priority", "customer_tier"]
TEXT_FEATURE = "text"
TARGET = "label"


def build_training_frame(tickets: pd.DataFrame) -> pd.DataFrame:
    features = build_feature_frame(tickets)
    model_features = features.drop(columns=["event_timestamp", "created_timestamp"])
    return tickets.merge(model_features, on="ticket_id")


def build_model(max_features: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(ngram_range=(1, 2), max_features=max_features), TEXT_FEATURE),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            ),
        ]
    )


def evaluate_predictions(y_true: pd.Series, y_pred: pd.Series) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
    }


def prediction_frame(tickets: pd.DataFrame) -> pd.DataFrame:
    return build_training_frame(tickets)
