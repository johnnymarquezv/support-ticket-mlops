from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models" / "latest"
REPORTS_DIR = PROJECT_ROOT / "reports"
FEATURE_REPO_DIR = PROJECT_ROOT / "feature_repo"
KFP_DIR = PROJECT_ROOT / "kfp"

RAW_TICKETS_PATH = RAW_DATA_DIR / "tickets.csv"
TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_PATH = PROCESSED_DATA_DIR / "test.csv"
FEATURES_PATH = PROCESSED_DATA_DIR / "ticket_features.parquet"
MODEL_PATH = MODEL_DIR / "model.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "metadata.json"
TRAIN_METRICS_PATH = REPORTS_DIR / "train_metrics.json"
EVAL_METRICS_PATH = REPORTS_DIR / "eval_metrics.json"
PROMOTION_PATH = MODEL_DIR / "promotion.json"


def ensure_project_dirs() -> None:
    for directory in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODEL_DIR,
        REPORTS_DIR,
        FEATURE_REPO_DIR / "data",
        KFP_DIR / "compiled",
    ]:
        directory.mkdir(parents=True, exist_ok=True)
