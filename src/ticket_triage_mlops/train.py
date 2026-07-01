from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from ticket_triage_mlops.config import configure_mlflow_environment, load_config
from ticket_triage_mlops.modeling import (
    TARGET,
    build_model,
    build_training_frame,
    evaluate_predictions,
)
from ticket_triage_mlops.paths import (
    MODEL_METADATA_PATH,
    MODEL_PATH,
    TRAIN_METRICS_PATH,
    TRAIN_PATH,
    ensure_project_dirs,
)


def _try_register_model(model_uri: str, model_name: str) -> tuple[str | None, str | None]:
    try:
        result = mlflow.register_model(model_uri=model_uri, name=model_name)
    except Exception as exc:  # noqa: BLE001 - registry support depends on the tracking backend.
        return None, f"Model registry unavailable: {exc}"
    return result.version, None


def train_model() -> dict[str, Any]:
    ensure_project_dirs()
    configure_mlflow_environment()
    config = load_config()

    train_df = pd.read_csv(TRAIN_PATH)
    frame = build_training_frame(train_df)
    x_train = frame.drop(columns=[TARGET])
    y_train = frame[TARGET]

    model = build_model(max_features=config.model.max_features)
    mlflow.set_experiment(config.mlflow.experiment_name)

    with mlflow.start_run() as run:
        model.fit(x_train, y_train)
        predictions = pd.Series(model.predict(x_train), index=y_train.index)
        metrics = evaluate_predictions(y_train, predictions)

        mlflow.log_param("model_type", "tfidf_logistic_regression")
        mlflow.log_param("max_features", config.model.max_features)
        mlflow.log_param("training_rows", len(frame))
        mlflow.log_metric("train_accuracy", metrics["accuracy"])
        mlflow.log_metric("train_macro_f1", metrics["macro_f1"])
        mlflow.log_metric("train_weighted_f1", metrics["weighted_f1"])
        mlflow.sklearn.log_model(model, artifact_path="model")

        model_uri = f"runs:/{run.info.run_id}/model"
        model_version, registry_warning = _try_register_model(
            model_uri=model_uri,
            model_name=config.mlflow.model_name,
        )

        joblib.dump(model, MODEL_PATH)
        metadata = {
            "model_name": config.mlflow.model_name,
            "model_version": model_version,
            "run_id": run.info.run_id,
            "model_uri": model_uri,
            "trained_at": datetime.now(tz=UTC).isoformat(),
            "classes": sorted(y_train.unique().tolist()),
            "registry_warning": registry_warning,
        }
        MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2))
        TRAIN_METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    return {"metadata": metadata, "metrics": metrics}


def main() -> None:
    result = train_model()
    print(
        "Trained model "
        f"{result['metadata']['model_name']} from run {result['metadata']['run_id']}"
    )


if __name__ == "__main__":
    main()
