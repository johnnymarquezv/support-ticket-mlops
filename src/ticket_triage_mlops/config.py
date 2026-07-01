from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from ticket_triage_mlops.paths import PROJECT_ROOT


class DataConfig(BaseModel):
    seed: int = 42
    samples_per_class: int = 40
    test_size: float = 0.25


class ModelConfig(BaseModel):
    min_macro_f1: float = 0.75
    max_features: int = 5000


class MLflowConfig(BaseModel):
    experiment_name: str = "support-ticket-triage"
    model_name: str = "support-ticket-triage"


class ProjectConfig(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)


def load_config(path: Path = PROJECT_ROOT / "params.yaml") -> ProjectConfig:
    if not path.exists():
        return ProjectConfig()
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise TypeError("params.yaml must contain a YAML mapping")
    return ProjectConfig.model_validate(raw)


def configure_mlflow_environment() -> None:
    """Use local tracking unless the caller points MLflow at Kubernetes."""
    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", load_config().mlflow.experiment_name)


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def as_json_dict(value: dict[str, Any]) -> dict[str, Any]:
    return value
