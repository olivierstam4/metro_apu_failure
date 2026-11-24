from datetime import date

import pyspark.sql.functions as F
import pytest

from metro_apu_failure.bronze import to_bronze
from metro_apu_failure.config import DATA

#     idx INT, timestamp TIMESTAMP,
#     TP2 DOUBLE, TP3 DOUBLE, H1 DOUBLE, DV_pressure DOUBLE, Reservoirs DOUBLE,
#     Oil_temperature DOUBLE, Motor_current DOUBLE,
#     COMP DOUBLE, DV_eletric DOUBLE, Towers DOUBLE, MPG DOUBLE, LPS DOUBLE,
#     Pressure_switch DOUBLE, Oil_level DOUBLE, Caudal_impulses DOUBLE

ROWS = [
    (
        0,
        "2020-03-01 23:59:55",
        -0.0120000000000004,
        9.358,
        9.34,
        -0.024,
        9.358,
        53.60000000000001,
        0.04,
        1.0,
        0.0,
        1.0,
        1.0,
        0.0,
        1.0,
        1.0,
        1.0,
    ),
    (
        10,
        "2020-03-02 00:00:05",
        10.1,
        10.0,
        0.01,
        2.05,
        9.9,
        67.25,
        7.1,
        0.0,
        1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
    ),
]


@pytest.fixture
def raw(spark):
    """Test against a raw DataFrame."""
    columns = ["idx", "timestamp", *DATA.analog, *DATA.digital]
    df = spark.createDataFrame(ROWS, schema=columns)
    return df.withColumn("timestamp", F.col("timestamp").cast("timestamp"))


def test_idx_is_dropped(raw):
    assert "idx" not in to_bronze(raw).columns


def test_digital_to_int(raw):
    out = to_bronze(raw)
    types = dict(out.dtypes)
    assert {c: types[c] for c in DATA.digital} == dict.fromkeys(DATA.digital, "int")


def test_date_around_midnight(raw):
    dates = [bronze["date"] for bronze in to_bronze(raw).orderBy("timestamp").collect()]
    assert dates == [date(2020, 3, 1), date(2020, 3, 2)]


def test_analog_values_unchanged(raw):
    columns = ["timestamp", *DATA.analog]
    expected = raw.select(columns).orderBy("timestamp").collect()
    actual = to_bronze(raw).select(columns).orderBy("timestamp").collect()
    assert actual == expected
