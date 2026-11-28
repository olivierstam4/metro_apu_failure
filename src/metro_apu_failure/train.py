import os

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from metro_apu_failure import config

FEATURES = [
    "avg_loading",
    "n_load_starts",
    "avg_TP2",
    "max_TP2",
    "avg_Reservoirs",
    "min_Reservoirs",
    "std_Reservoirs",
    "avg_DV_pressure",
    "avg_Oil_temperature",
    "max_Oil_temperature",
    "avg_Motor_current",
    "max_LPS",
]

MODEL_NAME = "metro-apu-failure"


def evaluate(test: pd.DataFrame, pred) -> dict:
    """Events detected (any alert inside the event) and false alarms per week (alerts on healthy windows)."""
    test = test.assign(pred=list(pred))
    detected = test[test["label"] == 1].groupby("event_id")["pred"].max()
    weeks = (test["window_end"].max() - test["window_end"].min()).days / 7
    false_alarms = ((test["pred"] == 1) & (test["label"] == 0)).sum()
    return {
        "events_detected": int(detected.sum()),
        "events_total": len(detected),
        "false_alarms_per_week": float(false_alarms / weeks),
    }


def run_train(training_set_path=config.PATHS.training_set) -> None:
    """Train on the train split, evaluate the rule and the model on test, register the model as champion."""
    data = pd.read_parquet(training_set_path)
    train, test = data[data["split"] == "train"], data[data["split"] == "test"]

    model = RandomForestClassifier(class_weight="balanced", random_state=42)
    model.fit(train[FEATURES], train["label"])

    val = data[data["split"] == "val"]
    # move from hard 0-1 to proibabilities to allow for threshold tuning
    val_proba = model.predict_proba(val[FEATURES])[:, 1]
    # change threshold so the simple model works better with the poor data we use.
    threshold = min(t for t in (0.5, 0.4, 0.3, 0.2, 0.1) if evaluate(val, val_proba > t)["false_alarms_per_week"] <= 1)

    forest = evaluate(test, model.predict_proba(test[FEATURES])[:, 1] > threshold)
    print("random forest:", forest)

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    with mlflow.start_run():
        mlflow.log_metrics(forest)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        mlflow.log_param("threshold", threshold)
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", info.registered_model_version)
