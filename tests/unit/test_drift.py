import json
from datetime import UTC, date, datetime, timedelta
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from metro_apu_failure.config import DriftConfig
from metro_apu_failure.drift import bin_share, get_drift, get_psi, make_reference

GOLD_SCHEMA = "window_end timestamp, is_usable boolean, avg_loading double, avg_Oil_temperature double, date date"


def make_test_reference():
    train = pd.DataFrame({"avg_loading": np.linspace(0, 0.3, 1000), "avg_Oil_temperature": np.linspace(50, 70, 1000)})
    return make_reference(train)


def write_gold(spark, path, loading, oil):
    """mock write gold"""
    rows = []
    for i in range(len(loading)):
        window_end = datetime(2020, 7, 15) + timedelta(minutes=5 * i)
        rows.append((window_end, True, float(loading[i]), float(oil[i]), date(2020, 7, 15)))
    spark.createDataFrame(rows, schema=GOLD_SCHEMA).write.partitionBy("date").parquet(str(path))


def test_psi_same():
    shares = [0.2, 0.3, 0.5]
    assert get_psi(shares, shares) == pytest.approx(0.0)


def test_psi_is_high():
    reference = [0.25, 0.25, 0.25, 0.25]
    today = [0.0, 0.0, 0.5, 0.5]
    assert get_psi(reference, today) > 0.25


def test_bin_share_counts_values_outside_the_edges():
    shares = bin_share([0.5, 1.5, 2.5], [1.0, 2.0])
    assert list(shares) == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_make_reference_10_bins():
    reference = make_test_reference()
    assert len(reference["avg_loading"]["edges"]) == 9
    assert len(reference["avg_loading"]["shares"]) == 10
    assert sum(reference["avg_loading"]["shares"]) == pytest.approx(1.0)
    json.dumps(reference)  # bugfix


def test_make_reference_no_double_edges():
    train = pd.DataFrame({"avg_loading": [0.0] * 950 + [1.0] * 50, "avg_Oil_temperature": np.linspace(50, 70, 1000)})
    reference = make_reference(train)
    assert reference["avg_loading"]["edges"] == [0.0]


def test_hot_day():
    reference = make_test_reference()
    hot_day = [75.0] * 100
    shares = bin_share(hot_day, reference["avg_Oil_temperature"]["edges"])
    assert get_psi(reference["avg_Oil_temperature"]["shares"], shares) > 0.25


def test_normal_day():
    reference = make_test_reference()
    normal_day = np.linspace(50, 70, 100)
    shares = bin_share(normal_day, reference["avg_Oil_temperature"]["edges"])
    assert get_psi(reference["avg_Oil_temperature"]["shares"], shares) < 0.1


def test_get_drift_pushes_psi(spark, tmp_path):
    reference = make_test_reference()
    write_gold(spark, tmp_path / "gold", loading=[0.8] * 150, oil=np.linspace(50, 70, 150))

    with (
        mock.patch("metro_apu_failure.drift.get_reference", return_value=reference),
        mock.patch("metro_apu_failure.drift.set_tracking_uri"),
        mock.patch("metro_apu_failure.drift.push_to_gateway") as push,
    ):
        get_drift(tmp_path / "gold", start="2020-07-15", end="2020-07-16", drift=DriftConfig(min_windows=100))

    push.assert_called_once()
    assert push.call_args.kwargs["job"] == "drift"
    registry = push.call_args.kwargs["registry"]
    assert registry.get_sample_value("metro_drift_psi", {"feature": "avg_loading"}) > 0.25
    assert registry.get_sample_value("metro_drift_psi", {"feature": "avg_Oil_temperature"}) < 0.1
    july_15 = datetime(2020, 7, 15, tzinfo=UTC).timestamp()
    assert registry.get_sample_value("metro_drift_data_day_timestamp_seconds") == july_15


def test_get_drift_little_windows(spark, tmp_path):
    write_gold(spark, tmp_path / "gold", loading=[0.1] * 20, oil=[60.0] * 20)

    with (
        mock.patch("metro_apu_failure.drift.get_reference") as get_reference,
        mock.patch("metro_apu_failure.drift.push_to_gateway") as push,
    ):
        get_drift(tmp_path / "gold", start="2020-07-15", end="2020-07-16")

    get_reference.assert_not_called()
    push.assert_not_called()


def test_get_drift_looks_at_week(spark, tmp_path):
    write_gold(spark, tmp_path / "gold", loading=[0.1] * 150, oil=[60.0] * 150)

    with (
        mock.patch("metro_apu_failure.drift.get_reference", return_value=make_test_reference()),
        mock.patch("metro_apu_failure.drift.set_tracking_uri"),
        mock.patch("metro_apu_failure.drift.push_to_gateway") as push,
    ):
        get_drift(tmp_path / "gold", start="2020-07-20", end="2020-07-21", drift=DriftConfig(min_windows=100))

    push.assert_called_once()
