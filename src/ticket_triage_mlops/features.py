from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from ticket_triage_mlops.paths import FEATURES_PATH, TEST_PATH, TRAIN_PATH, ensure_project_dirs

PRIORITY_SCORE = {"low": 0, "normal": 1, "high": 2, "urgent": 3}
TIER_SCORE = {"free": 0, "standard": 1, "business": 2, "enterprise": 3}
TECHNICAL_TERMS = {"error", "crash", "timeout", "loading", "fails", "export", "webhook"}
BILLING_TERMS = {"invoice", "refund", "charge", "billing", "receipt", "tax", "card"}


def _contains_any(text: str, terms: set[str]) -> int:
    lowered = text.lower()
    return int(any(term in lowered for term in terms))


def build_feature_frame(tickets: pd.DataFrame) -> pd.DataFrame:
    frame = tickets.copy()
    text = frame["text"].astype(str)
    frame["word_count"] = text.str.split().str.len().astype("int64")
    frame["char_count"] = text.str.len().astype("int64")
    frame["has_technical_terms"] = text.map(lambda value: _contains_any(value, TECHNICAL_TERMS))
    frame["has_billing_terms"] = text.map(lambda value: _contains_any(value, BILLING_TERMS))
    frame["priority_score"] = frame["priority"].map(PRIORITY_SCORE).fillna(0).astype("int64")
    frame["customer_tier_score"] = frame["customer_tier"].map(TIER_SCORE).fillna(0).astype("int64")
    frame["event_timestamp"] = pd.to_datetime(frame["created_at"], utc=True)
    frame["created_timestamp"] = datetime.now(tz=UTC)
    return frame[
        [
            "ticket_id",
            "event_timestamp",
            "created_timestamp",
            "word_count",
            "char_count",
            "has_technical_terms",
            "has_billing_terms",
            "priority_score",
            "customer_tier_score",
        ]
    ]


def load_all_processed_tickets() -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in [TRAIN_PATH, TEST_PATH] if path.exists()]
    if not frames:
        raise FileNotFoundError("Run `python -m ticket_triage_mlops.data` before building features")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ensure_project_dirs()
    feature_frame = build_feature_frame(load_all_processed_tickets())
    feature_frame.sort_values("ticket_id").to_parquet(FEATURES_PATH, index=False)
    print(f"Wrote {len(feature_frame)} feature rows to {FEATURES_PATH}")


if __name__ == "__main__":
    main()
