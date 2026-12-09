from datetime import UTC, datetime
from unittest import mock

import numpy as np
import pyspark.sql.functions as F

from metro_apu_failure.config import FEATURES
from metro_apu_failure.score import score_day

GOLD_SCHEMA = (
    "window_end timestamp, is_usable boolean, " + ", ".join(f"{name} double" for name in FEATURES) + ", date date"
)


class FakeModel:
    """Quick fake model so we do not need MLflow"""

    version = "23"

    def load_model_from_mlflow(self, model_name):
        pass

    def predict_batch(self, features):
        return np.full(len(features), 0.9), np.full(len(features), True)


def write_gold(spark, path, windows):
    """Quick helper to make some gold data rows"""
    rows = [(end, usable, *[1.0] * len(FEATURES), end.date()) for end, usable in windows]
    spark.createDataFrame(rows, schema=GOLD_SCHEMA).write.partitionBy("date").parquet(str(path))


def test_score_only_usable_windows(spark, tmp_path):
    gold_path = tmp_path / "gold"
    write_gold(
        spark,
        gold_path,
        [
            (datetime(2020, 7, 14, 23, 55, tzinfo=UTC), True),  # day before
            (datetime(2020, 7, 15, 10, 0, tzinfo=UTC), True),
            (datetime(2020, 7, 15, 10, 5, tzinfo=UTC), False),  # not usable: not scored
            (datetime(2020, 7, 15, 10, 10, tzinfo=UTC), True),
        ],
    )
    out = tmp_path / "predictions"

    with mock.patch("metro_apu_failure.score.Model", FakeModel), mock.patch("metro_apu_failure.score.set_tracking_uri"):
        score_day(gold_path, out, start="2020-07-15", end="2020-07-16")

    assert (out / "date=2020-07-15").exists()
    assert not (out / "date=2020-07-14").exists()  # day before is obv not scored
    predictions = spark.read.parquet(str(out))
    rows = predictions.select(
        F.date_format("window_end", "HH:mm").alias("end"), "probability", "failure", "model_version"
    ).collect()
    assert sorted(row["end"] for row in rows) == ["10:00", "10:10"]
    assert {(row["probability"], row["failure"], row["model_version"]) for row in rows} == {(0.9, True, "23")}


def test_score_write_nothing_day_wo_window(spark, tmp_path):
    gold_path = tmp_path / "gold"
    write_gold(spark, gold_path, [(datetime(2020, 7, 15, 10, 0, tzinfo=UTC), True)])
    out = tmp_path / "predictions"

    with mock.patch("metro_apu_failure.score.Model") as model, mock.patch("metro_apu_failure.score.set_tracking_uri"):
        score_day(gold_path, out, start="2026-11-28", end="2026-11-29")

    assert not out.exists()
    model.assert_not_called()
