from datetime import timedelta

from feast import Entity, FeatureService, FeatureView, Field, FileSource
from feast.types import Int64

ticket = Entity(name="ticket", join_keys=["ticket_id"])

ticket_source = FileSource(
    name="ticket_feature_source",
    path="../data/processed/ticket_features.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

ticket_features = FeatureView(
    name="ticket_features",
    entities=[ticket],
    ttl=timedelta(days=365),
    schema=[
        Field(name="word_count", dtype=Int64),
        Field(name="char_count", dtype=Int64),
        Field(name="has_technical_terms", dtype=Int64),
        Field(name="has_billing_terms", dtype=Int64),
        Field(name="priority_score", dtype=Int64),
        Field(name="customer_tier_score", dtype=Int64),
    ],
    online=True,
    source=ticket_source,
)

ticket_triage_service = FeatureService(
    name="ticket_triage_service",
    features=[ticket_features],
)
