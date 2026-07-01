from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from ticket_triage_mlops.api import app
from ticket_triage_mlops.data import CATEGORY_TEMPLATES, generate_tickets
from ticket_triage_mlops.features import build_feature_frame
from ticket_triage_mlops.modeling import TARGET, build_model, build_training_frame


def test_generate_tickets_has_expected_labels() -> None:
    tickets = generate_tickets(samples_per_class=3, seed=7)

    assert set(tickets["label"]) == set(CATEGORY_TEMPLATES)
    assert len(tickets) == 12
    assert tickets["ticket_id"].is_unique


def test_feature_frame_contains_expected_columns() -> None:
    tickets = generate_tickets(samples_per_class=2, seed=7)
    features = build_feature_frame(tickets)

    assert len(features) == len(tickets)
    assert {
        "ticket_id",
        "word_count",
        "char_count",
        "has_technical_terms",
        "has_billing_terms",
        "priority_score",
        "customer_tier_score",
    }.issubset(features.columns)


def test_model_can_fit_and_predict() -> None:
    tickets = generate_tickets(samples_per_class=5, seed=7)
    frame = build_training_frame(tickets)
    model = build_model(max_features=500)
    model.fit(frame.drop(columns=[TARGET]), frame[TARGET])

    predictions = pd.Series(model.predict(frame.drop(columns=[TARGET])))
    assert len(predictions) == len(frame)
    assert set(predictions).issubset(set(CATEGORY_TEMPLATES))


def test_health_endpoint_is_available() -> None:
    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] in {"ok", "model_missing"}
