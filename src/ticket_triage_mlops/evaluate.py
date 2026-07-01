from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd

from ticket_triage_mlops.config import load_config
from ticket_triage_mlops.modeling import TARGET, evaluate_predictions, prediction_frame
from ticket_triage_mlops.paths import EVAL_METRICS_PATH, MODEL_PATH, TEST_PATH, ensure_project_dirs


def evaluate_model() -> dict[str, Any]:
    ensure_project_dirs()
    config = load_config()
    model = joblib.load(MODEL_PATH)
    test_df = pd.read_csv(TEST_PATH)
    frame = prediction_frame(test_df)
    x_test = frame.drop(columns=[TARGET])
    y_test = frame[TARGET]

    predictions = pd.Series(model.predict(x_test), index=y_test.index)
    metrics = evaluate_predictions(y_test, predictions)
    metrics["min_macro_f1"] = config.model.min_macro_f1
    metrics["passed"] = metrics["macro_f1"] >= config.model.min_macro_f1
    EVAL_METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    if not metrics["passed"]:
        raise RuntimeError(
            f"macro_f1={metrics['macro_f1']:.3f} is below "
            f"threshold={config.model.min_macro_f1:.3f}"
        )
    return metrics


def main() -> None:
    metrics = evaluate_model()
    print(f"Evaluation passed with macro_f1={metrics['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
