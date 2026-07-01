from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from functools import lru_cache
from time import perf_counter
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from ticket_triage_mlops.modeling import prediction_frame
from ticket_triage_mlops.paths import MODEL_METADATA_PATH, MODEL_PATH

REQUEST_COUNT = Counter(
    "ticket_triage_requests_total",
    "Total prediction requests.",
    ["endpoint", "status"],
)
PREDICTION_COUNT = Counter(
    "ticket_triage_predictions_total",
    "Predictions by support ticket category.",
    ["label"],
)
REQUEST_LATENCY = Histogram(
    "ticket_triage_request_seconds",
    "Prediction request latency in seconds.",
)
MODEL_INFO = Gauge(
    "ticket_triage_model_info",
    "Loaded model metadata.",
    ["model_name", "model_version", "run_id"],
)


class TicketRequest(BaseModel):
    subject: str = Field(..., min_length=3)
    body: str = Field(..., min_length=3)
    priority: str = Field(default="normal")
    customer_tier: str = Field(default="standard")
    ticket_id: int = Field(default=999_999, ge=1)


class PredictionResponse(BaseModel):
    label: str
    probabilities: dict[str, float]
    model_name: str
    model_version: str | None
    run_id: str | None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None
    model_version: str | None


@lru_cache(maxsize=1)
def load_model_bundle() -> tuple[Any, dict[str, Any]]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found at {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(MODEL_METADATA_PATH.read_text()) if MODEL_METADATA_PATH.exists() else {}
    MODEL_INFO.labels(
        model_name=str(metadata.get("model_name", "unknown")),
        model_version=str(metadata.get("model_version", "none")),
        run_id=str(metadata.get("run_id", "none")),
    ).set(1)
    return model, metadata


def _request_to_frame(request: TicketRequest) -> pd.DataFrame:
    now = datetime.now(tz=UTC).isoformat()
    text = f"{request.subject}. {request.body}"
    return pd.DataFrame(
        [
            {
                "ticket_id": request.ticket_id,
                "created_at": now,
                "subject": request.subject,
                "body": request.body,
                "text": text,
                "priority": request.priority,
                "customer_tier": request.customer_tier,
            }
        ]
    )


app = FastAPI(
    title="Support Ticket MLOps",
    description="Support ticket triage API with MLflow model metadata and Prometheus metrics.",
    version="0.1.0",
)
app.mount("/metrics", make_asgi_app())


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        _, metadata = load_model_bundle()
    except FileNotFoundError:
        return HealthResponse(
            status="model_missing",
            model_loaded=False,
            model_name=None,
            model_version=None,
        )
    model_version = metadata.get("model_version")
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=metadata.get("model_name"),
        model_version=str(model_version) if model_version is not None else None,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: TicketRequest) -> PredictionResponse:
    start = perf_counter()
    try:
        model, metadata = load_model_bundle()
        frame = prediction_frame(_request_to_frame(request))
        label = str(model.predict(frame)[0])
        classes = [str(label_value) for label_value in model.classes_]
        probabilities = {
            class_name: float(probability)
            for class_name, probability in zip(classes, model.predict_proba(frame)[0], strict=True)
        }
    except Exception as exc:  # noqa: BLE001 - convert model/runtime failures to API errors.
        REQUEST_COUNT.labels(endpoint="/predict", status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        REQUEST_LATENCY.observe(perf_counter() - start)

    REQUEST_COUNT.labels(endpoint="/predict", status="ok").inc()
    PREDICTION_COUNT.labels(label=label).inc()
    model_name = metadata.get("model_name", os.getenv("MODEL_NAME", "support-ticket-triage"))
    return PredictionResponse(
        label=label,
        probabilities=probabilities,
        model_name=str(model_name),
        model_version=str(metadata["model_version"]) if metadata.get("model_version") else None,
        run_id=metadata.get("run_id"),
    )


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
