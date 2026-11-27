from datetime import datetime, timedelta

import pyspark.sql.functions as F
import pytest

from metro_apu_failure.config import DATA, QualityConfig
from metro_apu_failure.silver import add_quality_flags, run_silver


def make_readings(spark, rows):
    """Make a DataFrame with the bronze schema, from a list of (timestamp, value)."""
    # float(): the schema says double, so a value like 1 must become 1.0.
    data = [(timestamp, float(value)) for timestamp, value in rows]
    df = spark.createDataFrame(data, schema="timestamp string, value double")
    df = df.withColumn("timestamp", F.col("timestamp").cast("timestamp"))
    for column in DATA.analog:
        df = df.withColumn(column, F.col("value"))
    for column in DATA.digital:
        df = df.withColumn(column, F.lit(0))
    df = df.withColumn("date", F.to_date("timestamp"))
    return df.drop("value")


def values(df, column):
    """Return one column as a Python list, in time order."""
    rows = df.orderBy("timestamp").collect()
    return [row[column] for row in rows]


def write_bronze(df, folder):
    """Save a test DataFrame partitioned by date."""
    df.write.partitionBy("date").parquet(str(folder))
    return folder


def test_delta_readings(spark):
    rows = [
        ("2020-03-01 00:00:00", 1.0),
        ("2020-03-01 00:00:10", 2.0),
        ("2020-03-01 00:02:10", 3.0),
    ]
    df = make_readings(spark, rows)

    out = add_quality_flags(df)

    assert values(out, "dt") == [None, 10, 120]


def test_60_sec_gap_sets_gap_before(spark):
    rows = [
        ("2020-03-01 00:00:00", 1.0),
        ("2020-03-01 00:00:10", 2.0),
        ("2020-03-01 00:02:10", 3.0),
    ]
    out = add_quality_flags(make_readings(spark, rows))
    assert values(out, "gap_before") == [True, False, True]


def test_first_row_counts_as_after_long_gap(spark):
    # Arrange: one single reading.
    # Assert: gap_before == [True] and in_warmup == [True]
    out = add_quality_flags(make_readings(spark, [("2020-03-01 00:00:00", 1.0)]))
    assert values(out, "gap_before") == [True]
    assert values(out, "in_warmup") == [True]


def test_short_gap_gives_no_warmup(spark):
    out = add_quality_flags(
        make_readings(
            spark,
            [
                ("2020-03-01 00:00:00", 1.0),
                ("2020-03-01 00:40:00", 2.0),
                ("2020-03-01 00:40:10", 3.0),
            ],
        )
    )
    assert values(out, "gap_before") == [True, True, False]
    assert values(out, "in_warmup") == [True, False, False]


def test_warmup_lasts_30_minutes_after_long_gap(spark):
    out = add_quality_flags(
        make_readings(
            spark,
            [
                ("2020-03-01 00:00:00", 1.0),
                ("2020-03-01 02:00:00", 2.0),
                ("2020-03-01 02:29:00", 3.0),
                ("2020-03-01 02:31:00", 4.0),
            ],
        )
    )
    assert values(out, "in_warmup") == [True, True, True, False]


FROZEN_60S = QualityConfig(frozen_secs=60)


def rows_every_10s(values):
    """helper to make multiple rows for every 10 seconds"""
    start = datetime(2020, 3, 1)
    return [(str(start + timedelta(seconds=10 * i)), v) for i, v in enumerate(values)]


def test_frozen_threshold_exceeds(spark):
    # 7 frozen readings reaches threshold for this config
    df = make_readings(spark, rows_every_10s([1.0] * 7))

    out = add_quality_flags(df, quality=FROZEN_60S)

    assert values(out, "is_frozen") == [False] * 6 + [True]


def test_under_frozen_threshold(spark):
    # Less then threshold, so not frozen
    df = make_readings(spark, rows_every_10s([1.0] * 5))

    out = add_quality_flags(df, quality=FROZEN_60S)

    assert not any(values(out, "is_frozen"))


def test_one_changed_column_ends_a_freeze(spark):
    # No purely identical readings, so not frozen
    df = make_readings(spark, rows_every_10s([1.0] * 7))
    df = df.withColumn(
        "TP2",
        F.when(F.col("timestamp") == "2020-03-01 00:00:40", 2.0).otherwise(F.col("TP2")),
    )

    out = add_quality_flags(df, quality=FROZEN_60S)

    assert not any(values(out, "is_frozen"))


def test_is_valid_means_not_frozen_and_not_in_warmup(spark):
    rows = [(f"2020-03-01 00:{minute:02d}:00", 1.0) for minute in range(32)]
    rows += [("2020-03-01 00:32:00", 6.0), ("2020-03-01 00:33:00", 7.0)]

    out = add_quality_flags(make_readings(spark, rows))

    for row in out.collect():
        assert row["is_valid"] == (not row["is_frozen"] and not row["in_warmup"])
    assert set(values(out, "is_valid")) == {True, False}


def test_only_the_flag_columns_are_added(spark):
    df = make_readings(spark, [("2020-03-01 00:00:00", 1.0)])

    out = add_quality_flags(df)

    flags = ["dt", "gap_before", "in_warmup", "is_frozen", "is_valid"]
    assert out.columns == df.columns + flags


def test_custom_thresholds_are_used(spark):
    rows = [("2020-03-01 00:00:00", 1.0), ("2020-03-01 00:40:00", 2.0)]
    df = make_readings(spark, rows)
    quality = QualityConfig(long_gap_secs=10 * 60)

    default = add_quality_flags(df)
    custom = add_quality_flags(df, quality=quality)

    assert values(default, "in_warmup") == [True, False]
    assert values(custom, "in_warmup") == [True, True]


@pytest.fixture
def bronze_two_days(spark, tmp_path):
    """Bronze Parquet on disk: two readings on 1 March, one on 2 March."""
    rows = [
        ("2020-03-01 12:00:00", 1.0),
        ("2020-03-01 12:00:10", 2.0),
        ("2020-03-02 12:00:00", 3.0),
    ]
    return write_bronze(make_readings(spark, rows), tmp_path / "bronze")


def test_run_silver_keeps_every_row(spark, tmp_path, bronze_two_days):
    silver = tmp_path / "silver"

    run_silver(bronze_two_days, silver)

    # Flags only, so no row is lost. One folder per day, like bronze.
    assert spark.read.parquet(str(silver)).count() == 3
    assert (silver / "date=2020-03-01").exists()
    assert (silver / "date=2020-03-02").exists()


def test_run_silver_plus_one_day(spark, tmp_path, bronze_two_days):
    silver = tmp_path / "silver"

    run_silver(bronze_two_days, silver, start="2020-03-02", end="2020-03-03")

    assert not (silver / "date=2020-03-01").exists()
    assert spark.read.parquet(str(silver)).count() == 1


def test_one_day_run_looks_back_before_midnight(spark, tmp_path):
    rows = [
        ("2020-03-01 21:00:00", 1.0),
        ("2020-03-01 23:50:00", 2.0),
        ("2020-03-01 23:59:50", 3.0),
        ("2020-03-02 00:00:00", 4.0),
        ("2020-03-02 00:10:00", 5.0),
        ("2020-03-02 00:25:00", 6.0),
    ]
    bronze = write_bronze(make_readings(spark, rows), tmp_path / "bronze")
    silver = tmp_path / "silver"

    run_silver(bronze, silver, start="2020-03-02", end="2020-03-03")

    out = spark.read.parquet(str(silver))
    assert values(out, "gap_before") == [False, True, True]
    assert values(out, "in_warmup") == [True, True, False]


def test_rerun_keeps_other_days(spark, tmp_path, bronze_two_days):
    silver = tmp_path / "silver"
    run_silver(bronze_two_days, silver)
    run_silver(bronze_two_days, silver, start="2020-03-02", end="2020-03-03")

    assert spark.read.parquet(str(silver)).count() == 3
