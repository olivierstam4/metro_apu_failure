import logging

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException
from sklearn.ensemble import RandomForestClassifier

from metro_apu_failure import config
from metro_apu_failure.drift import make_reference
from metro_apu_failure.mlflow_utils import MODEL_NAME, Model, set_tracking_uri

logger = logging.getLogger(__name__)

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
    """Train on the train split, evaluate the rule and the model on test,
    register the model as champion if better than original."""
    data = pd.read_parquet(training_set_path)
    train, test = data[data["split"] == "train"], data[data["split"] == "test"]

    model = RandomForestClassifier(class_weight="balanced", random_state=42)
    model.fit(train[FEATURES], train["label"])

    val = data[data["split"] == "val"]
    # move from hard 0-1 to proibabilities to allow for threshold tuning
    val_proba = model.predict_proba(val[FEATURES])[:, 1]
    # change threshold so the simple model works better with the poor data we use.
    threshold = min(
        (t for t in (0.5, 0.4, 0.3, 0.2, 0.1) if evaluate(val, val_proba > t)["false_alarms_per_week"] <= 1),
        default=0.5,
    )

    new_model = evaluate(test, model.predict_proba(test[FEATURES])[:, 1] > threshold)
    logger.info("random forest: %s", new_model)

    set_tracking_uri()

    champion_model = eval_champion_on_test(test)
    is_better = champion_model is None or as_good_or_better(new_model, champion_model)
    logger.info(f"Is new model as good or better than champion: {is_better}")

    with mlflow.start_run():
        mlflow.log_metrics(new_model)
        mlflow.log_dict(make_reference(train), config.DRIFT.reference_file)
        if champion_model is not None:
            mlflow.log_metrics({f"champion_{k}": v for k, v in champion_model.items()})
        mlflow.log_param("threshold", threshold)
        mlflow.set_tag("is_better_than_champion", is_better)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    if is_better:
        mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", info.registered_model_version)
        logger.info(f"Champion is now updated (version {info.registered_model_version})")


def eval_champion_on_test(test: pd.DataFrame) -> dict | None:
    """Load the champion model from MLflow and evaluate it on the test set."""
    model = Model()
    try:
        model.load_model_from_mlflow(MODEL_NAME)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise  # for the first ever run it could be that there is no champion model yet, which is fine
        return None  # So we have nothing to compare with
    _, failures = model.predict_batch(test[FEATURES])
    return evaluate(test, failures)


def as_good_or_better(new_model, champion_model) -> bool:
    """Return True if the new model is as good or better than the champion model.
    Evaluate on same (newest) test set for fair comparison.
    events detected is more important than false alarms."""
    if new_model["events_detected"] != champion_model["events_detected"]:
        return new_model["events_detected"] > champion_model["events_detected"]
    return new_model["false_alarms_per_week"] <= champion_model["false_alarms_per_week"]
