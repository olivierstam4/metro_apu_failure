import logging
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pyspark.sql.functions as F
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from metro_apu_failure import config
from metro_apu_failure.mlflow_utils import MODEL_NAME, set_tracking_uri
from metro_apu_failure.spark import get_spark

logger = logging.getLogger(__name__)


def bin_share(values, edges):
    """Return the share of values in each bin defined by edges"""
    return np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1) / len(values)


def make_reference(train: pd.DataFrame, drift: config.DriftConfig = config.DRIFT) -> dict:
    """Make a reference distribution for the features in the training set"""
    bins = np.linspace(0, 1, drift.drift_bins + 1)[1:-1]  # exclude 0 and 1
    reference = {}
    for feature in drift.features:
        edges = np.unique(np.quantile(train[feature], bins))
        reference[feature] = {
            "edges": edges.tolist(),
            "shares": bin_share(train[feature], edges).tolist(),
        }
    return reference


def get_psi(reference, current, eps: float = config.DRIFT.drift_epsilon) -> float:
    """PSI calculation with clipping"""
    expected, actual = np.clip(reference, eps, None), np.clip(current, eps, None)
    return float(np.sum((expected - actual) * np.log(expected / actual)))


def get_reference(reference_file: str = config.DRIFT.reference_file, model_name: str = MODEL_NAME) -> dict:
    """load reference distribution from mlflow"""
    model = mlflow.MlflowClient().get_model_version_by_alias(model_name, "champion")
    return mlflow.artifacts.load_dict(f"runs:/{model.run_id}/{reference_file}")


def get_drift(
    gold_path: str | Path = config.PATHS.gold,
    start: str | None = None,
    end: str | None = None,
    drift: config.DriftConfig = config.DRIFT,
) -> None:
    """PSI of the usable gold windows in window_days, pushed to the Pushgateway."""
    first_day = start
    if end is not None:
        first_day = str((pd.Timestamp(end) - pd.Timedelta(days=drift.window_days)).date())

    gold = get_spark().read.parquet(str(gold_path)).filter(F.col("is_usable"))

    if first_day is not None:
        gold = gold.filter(F.col("date") >= F.lit(first_day).cast("date"))

    if end is not None:
        gold = gold.filter(F.col("date") < F.lit(end).cast("date"))

    windows = gold.select(*drift.features).toPandas()

    if len(windows) < drift.min_windows:
        logger.warning(
            "%d usable windows in [%s, %s), need %d: skipping", len(windows), first_day, end, drift.min_windows
        )
        return

    set_tracking_uri()
    reference = get_reference(drift.reference_file)
    registry = CollectorRegistry()
    gauge = Gauge("metro_drift_psi", "PSI against training windows", ["feature"], registry=registry)
    for feature in drift.features:
        value = get_psi(reference[feature]["shares"], bin_share(windows[feature], reference[feature]["edges"]))
        gauge.labels(feature=feature).set(value)
        logger.info(f"PSI {feature} = {value:.3f}")
    if start is not None:
        data_day = Gauge("metro_drift_data_day_timestamp_seconds", "Last day of the PSI window", registry=registry)
        data_day.set(pd.Timestamp(start, tz="UTC").timestamp())
    push_to_gateway(os.environ.get("PUSHGATEWAY_URL", "localhost:9091"), job="drift", registry=registry)
