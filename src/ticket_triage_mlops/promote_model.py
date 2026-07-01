from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from typing import Any

from mlflow import MlflowClient

from ticket_triage_mlops.config import configure_mlflow_environment, load_config
from ticket_triage_mlops.paths import (
    EVAL_METRICS_PATH,
    MODEL_METADATA_PATH,
    PROMOTION_PATH,
    ensure_project_dirs,
)


def promote_model() -> dict[str, Any]:
    ensure_project_dirs()
    configure_mlflow_environment()
    config = load_config()
    alias = os.getenv("MODEL_ALIAS", "champion")
    metrics = json.loads(EVAL_METRICS_PATH.read_text())
    metadata = json.loads(MODEL_METADATA_PATH.read_text())

    if metrics["macro_f1"] < config.model.min_macro_f1:
        raise RuntimeError("Cannot promote a model that failed evaluation")

    alias_warning = None
    model_version = metadata.get("model_version")
    if model_version:
        try:
            MlflowClient().set_registered_model_alias(
                name=config.mlflow.model_name,
                alias=alias,
                version=str(model_version),
            )
        except Exception as exc:  # noqa: BLE001 - local file stores may not support aliases.
            alias_warning = f"Could not set registry alias: {exc}"
    else:
        alias_warning = "No registered model version was produced by this tracking backend"

    promotion = {
        "model_name": config.mlflow.model_name,
        "model_version": model_version,
        "alias": alias,
        "run_id": metadata["run_id"],
        "macro_f1": metrics["macro_f1"],
        "promoted_at": datetime.now(tz=UTC).isoformat(),
        "alias_warning": alias_warning,
    }
    PROMOTION_PATH.write_text(json.dumps(promotion, indent=2))
    return promotion


def main() -> None:
    promotion = promote_model()
    print(
        f"Promoted {promotion['model_name']} version "
        f"{promotion['model_version']} as {promotion['alias']}"
    )


if __name__ == "__main__":
    main()
