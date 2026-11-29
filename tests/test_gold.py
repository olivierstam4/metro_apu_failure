from datetime import UTC, datetime

from pyspark.sql import functions as F

from metro_apu_failure.config import WindowConfig
from metro_apu_failure.gold import add_load_starts, make_windows, run_gold

LOAD_SCHEMA = "timestamp timestamp, COMP int, gap_before boolean"

SILVER_SCHEMA = (
    "timestamp timestamp, COMP int, gap_before boolean, is_valid boolean, "
    "TP2 double, Reservoirs double, DV_pressure double, "
    "Oil_temperature double, Motor_current double, LPS int, date date"
)

SMALL_WINDOW = WindowConfig(window_length_minutes=1, stride="1 minute", min_coverage=0.5)

GOLD_INPUT_SCHEMA = (
    "timestamp timestamp, COMP int, load_start int, is_valid boolean, "
    "TP2 double, Reservoirs double, DV_pressure double, "
    "Oil_temperature double, Motor_current double, LPS int"
)


def get_load_starts(df):
    result = add_load_starts(df).orderBy("timestamp").collect()
    return [row["load_start"] for row in result]


def test_start_loading_second_row(spark):
    rows = [
        (datetime(2020, 3, 1, 0, 0, 0), 1, False),  # idle
        (datetime(2020, 3, 1, 0, 0, 10), 1, False),  # idle
        (datetime(2020, 3, 1, 0, 0, 20), 0, False),  # loading
        (datetime(2020, 3, 1, 0, 0, 30), 0, False),  # loading -> start!
        (datetime(2020, 3, 1, 0, 0, 40), 0, False),  # still loading
    ]
    df = spark.createDataFrame(rows, schema=LOAD_SCHEMA)

    assert get_load_starts(df) == [0, 0, 0, 1, 0]


def test_not_loading_one_zero(spark):
    rows = [
        (datetime(2020, 3, 1, 0, 0, 0), 1, False),  # idle
        (datetime(2020, 3, 1, 0, 0, 10), 1, False),  # idle
        (datetime(2020, 3, 1, 0, 0, 20), 0, False),  # loading
        (datetime(2020, 3, 1, 0, 0, 30), 1, False),  # idle
        (datetime(2020, 3, 1, 0, 0, 40), 1, False),  # idle
    ]

    df = spark.createDataFrame(rows, schema=LOAD_SCHEMA)

    assert get_load_starts(df) == [0, 0, 0, 0, 0]


def test_not_loading_after_gap(spark):
    rows = [
        (datetime(2020, 3, 1, 0, 0, 0), 1, False),  # idle
        (datetime(2020, 3, 1, 0, 0, 10), 1, False),  # idle
        (datetime(2020, 3, 1, 0, 0, 20), 0, False),  # 'loading'
        (datetime(2020, 3, 1, 0, 2, 30), 0, True),  # loading, but after gap
    ]
    df = spark.createDataFrame(rows, schema=LOAD_SCHEMA)

    assert get_load_starts(df) == [0, 0, 0, 0]


def get_gold_reading(second, comp, is_valid=True):
    """Make a mock get_gold_reading"""
    return (datetime(2020, 3, 1, 0, 0, second), comp, 0, is_valid, 1.0, 1.0, 1.0, 1.0, 1.0, 0)


def test_avg_loading(spark):
    rows = [
        get_gold_reading(0, comp=0),
        get_gold_reading(10, comp=0),
        get_gold_reading(20, comp=0),
        get_gold_reading(30, comp=1),
        get_gold_reading(40, comp=1),
        get_gold_reading(50, comp=1),
    ]
    df = spark.createDataFrame(rows, schema=GOLD_INPUT_SCHEMA)

    window = make_windows(df, window=SMALL_WINDOW).collect()[0]

    assert window["avg_loading"] == 0.5
    assert window["n_valid_rows"] == 6
    assert window["avg_Oil_temperature"] == 1.0


def test_invalid_rows_ignored(spark):
    rows = [
        get_gold_reading(0, comp=1),
        get_gold_reading(10, comp=1),
        get_gold_reading(20, comp=1),
        get_gold_reading(30, comp=0, is_valid=False),
        get_gold_reading(40, comp=0, is_valid=False),
    ]
    df = spark.createDataFrame(rows, schema=GOLD_INPUT_SCHEMA)

    window = make_windows(df, window=SMALL_WINDOW).collect()[0]

    assert window["n_valid_rows"] == 3
    assert window["avg_loading"] == 0.0


def test_discard_too_few_rows(spark):
    rows = [get_gold_reading(0, comp=1), get_gold_reading(10, comp=1)]  # small needs 3 rows
    df = spark.createDataFrame(rows, schema=GOLD_INPUT_SCHEMA)

    window = make_windows(df, window=SMALL_WINDOW).collect()[0]

    assert window["is_usable"] is False


def create_silver_row(hour, minute):
    """Create silver row"""
    time = datetime(2020, 3, 1, hour, minute, tzinfo=UTC)
    return (time, 1, False, True, 1.0, 1.0, 0.0, 1.0, 1.0, 0, time.date())


def test_run_gold_one_row_per_window(spark, tmp_path):
    rows = [create_silver_row(23, minute) for minute in (40, 45, 50, 55)]
    silver_path = tmp_path / "silver"
    spark.createDataFrame(rows, schema=SILVER_SCHEMA).write.partitionBy("date").parquet(str(silver_path))
    gold_path = tmp_path / "gold"
    run_gold(silver_path, gold_path)
    gold = spark.read.parquet(str(gold_path))
    assert gold.count() == gold.select("window_end").distinct().count()


def test_run_gold_partitions_by_window_end_date(spark, tmp_path):
    # The window goes over the night to the next day, so only for the next day a partition is created
    rows = [create_silver_row(23, 55)]
    silver_path = tmp_path / "silver"
    spark.createDataFrame(rows, schema=SILVER_SCHEMA).write.partitionBy("date").parquet(str(silver_path))
    gold_path = tmp_path / "gold"

    run_gold(silver_path, gold_path)

    assert (gold_path / "date=2020-03-02").exists()
    assert not (gold_path / "date=2020-03-01").exists()


def test_run_gold_one_day_uses_the_evening_before(spark, tmp_path):
    times = [
        datetime(2020, 3, 1, 23, 58, tzinfo=UTC),
        datetime(2020, 3, 1, 23, 59, tzinfo=UTC),
        datetime(2020, 3, 2, 0, 0, 30, tzinfo=UTC),
    ]
    rows = [(time, 1, False, True, 1.0, 1.0, 0.0, 1.0, 1.0, 0, time.date()) for time in times]
    silver_path = tmp_path / "silver"
    spark.createDataFrame(rows, schema=SILVER_SCHEMA).write.partitionBy("date").parquet(str(silver_path))
    gold_path = tmp_path / "gold"

    run_gold(silver_path, gold_path, SMALL_WINDOW, start="2020-03-02", end="2020-03-03")

    assert (gold_path / "date=2020-03-02").exists()
    assert not (gold_path / "date=2020-03-01").exists()
    gold = spark.read.parquet(str(gold_path))
    ends = {row["end"] for row in gold.select(F.date_format("window_end", "yyyy-MM-dd HH:mm").alias("end")).collect()}
    assert ends == {"2020-03-02 00:00", "2020-03-02 00:01"}
