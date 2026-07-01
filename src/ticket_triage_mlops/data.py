from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

import pandas as pd
from sklearn.model_selection import train_test_split

from ticket_triage_mlops.config import load_config
from ticket_triage_mlops.paths import RAW_TICKETS_PATH, TEST_PATH, TRAIN_PATH, ensure_project_dirs

CATEGORY_TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "invoice shows a duplicate charge for my subscription",
        "refund has not arrived after the cancellation",
        "card was declined when trying to update billing",
        "tax amount on the receipt looks incorrect",
        "need help changing the billing contact",
    ],
    "technical": [
        "app crashes every time I upload the report",
        "dashboard is loading with a blank screen",
        "integration webhook returns a timeout error",
        "cannot export the analytics CSV file",
        "mobile login fails after the latest update",
    ],
    "account": [
        "please reset access for the account owner",
        "cannot invite a new teammate to the workspace",
        "need to update the email address on my profile",
        "two factor authentication codes are not working",
        "user role changed and permissions look wrong",
    ],
    "shipping": [
        "package tracking has not updated in several days",
        "order was delivered to the wrong address",
        "need to change the shipping method before dispatch",
        "replacement item arrived damaged in transit",
        "delivery estimate changed after checkout",
    ],
}

PRIORITIES = ["low", "normal", "high", "urgent"]
CUSTOMER_TIERS = ["free", "standard", "business", "enterprise"]


def _ticket_text(label: str, rng: random.Random) -> tuple[str, str]:
    phrase = rng.choice(CATEGORY_TEMPLATES[label])
    account_hint = rng.choice(
        [
            "The customer has already tried the help center steps.",
            "They are asking for a same day response.",
            "The issue affects a single user.",
            "The issue blocks a team workflow.",
        ]
    )
    subject = phrase.capitalize()
    body = f"{phrase}. {account_hint}"
    return subject, body


def generate_tickets(samples_per_class: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows: list[dict[str, object]] = []

    ticket_id = 1
    for label in sorted(CATEGORY_TEMPLATES):
        for _ in range(samples_per_class):
            subject, body = _ticket_text(label, rng)
            created_at = start + timedelta(hours=ticket_id * 3)
            priority = rng.choices(PRIORITIES, weights=[0.15, 0.5, 0.25, 0.1], k=1)[0]
            tier = rng.choices(CUSTOMER_TIERS, weights=[0.3, 0.35, 0.25, 0.1], k=1)[0]
            rows.append(
                {
                    "ticket_id": ticket_id,
                    "created_at": created_at.isoformat(),
                    "subject": subject,
                    "body": body,
                    "text": f"{subject}. {body}",
                    "priority": priority,
                    "customer_tier": tier,
                    "label": label,
                }
            )
            ticket_id += 1

    rng.shuffle(rows)
    return pd.DataFrame(rows).sort_values("ticket_id").reset_index(drop=True)


def write_splits(df: pd.DataFrame, test_size: float, seed: int) -> None:
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )
    RAW_TICKETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_TICKETS_PATH, index=False)
    train_df.sort_values("ticket_id").to_csv(TRAIN_PATH, index=False)
    test_df.sort_values("ticket_id").to_csv(TEST_PATH, index=False)


def main() -> None:
    ensure_project_dirs()
    config = load_config()
    df = generate_tickets(
        samples_per_class=config.data.samples_per_class,
        seed=config.data.seed,
    )
    write_splits(df=df, test_size=config.data.test_size, seed=config.data.seed)
    print(f"Wrote {len(df)} tickets to {RAW_TICKETS_PATH}")


if __name__ == "__main__":
    main()
