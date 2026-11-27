from datetime import datetime

from metro_apu_failure.config import WindowConfig
from metro_apu_failure.gold import add_load_starts, make_windows

SCHEMA = "timestamp timestamp, COMP int, gap_before boolean"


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
    df = spark.createDataFrame(rows, schema=SCHEMA)

    assert get_load_starts(df) == [0, 0, 0, 1, 0]


def test_not_loading_one_zero(spark):
    rows = [
        (datetime(2020, 3, 1, 0, 0, 0), 1, False),  # idle
        (datetime(2020, 3, 1, 0, 0, 10), 1, False),  # idle
        (datetime(2020, 3, 1, 0, 0, 20), 0, False),  # loading
        (datetime(2020, 3, 1, 0, 0, 30), 1, False),  # idle
        (datetime(2020, 3, 1, 0, 0, 40), 1, False),  # idle
    ]
    df = spark.createDataFrame(rows, schema=SCHEMA)

    assert get_load_starts(df) == [0, 0, 0, 0, 0]


def test_not_loading_after_gap(spark):
    rows = [
        (datetime(2020, 3, 1, 0, 0, 0), 1, False),  # idle
        (datetime(2020, 3, 1, 0, 0, 10), 1, False),  # idle
        (datetime(2020, 3, 1, 0, 0, 20), 0, False),  # 'loading'
        (datetime(2020, 3, 1, 0, 2, 30), 0, True),  # loading, but after gap
    ]
    df = spark.createDataFrame(rows, schema=SCHEMA)

    assert get_load_starts(df) == [0, 0, 0, 0]


SMALL_WINDOW = WindowConfig(length="1 minute", stride="1 minute", min_valid_rows=3)

GOLD_INPUT_SCHEMA = (
    "timestamp timestamp, COMP int, load_start int, is_valid boolean, "
    "TP2 double, Reservoirs double, DV_pressure double, "
    "Oil_temperature double, Motor_current double, LPS int"
)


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
