from datetime import datetime

from metro_apu_failure.gold import add_load_starts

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
