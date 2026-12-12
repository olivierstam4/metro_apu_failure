from datetime import date

import pyspark.sql.functions as F
import pytest
from py4j.protocol import Py4JJavaError

from metro_apu_failure.bronze import run_bronze, to_bronze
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


HEADER = (
    ",timestamp,TP2,TP3,H1,DV_pressure,Reservoirs,Oil_temperature,Motor_current,"
    "COMP,DV_eletric,Towers,MPG,LPS,Pressure_switch,Oil_level,Caudal_impulses"
)

GOOD_VALUES = "1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0"

BAD_VALUES = "foo,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0"

THREE_DAYS = [
    f"0,2020-03-01 12:00:00,{GOOD_VALUES}",
    f"1,2020-03-02 12:00:00,{GOOD_VALUES}",
    f"2,2020-03-03 12:00:00,{GOOD_VALUES}",
]


def write_csv(path, lines):
    """Write a raw-style CSV: the header, then one line per reading."""
    path.write_text(HEADER + "\n" + "\n".join(lines) + "\n")
    return path


def read_dates(spark, folder):
    """Read what run_bronze wrote and return the dates in it, sorted."""
    rows = spark.read.parquet(str(folder)).select("date").distinct().collect()
    return sorted(row["date"] for row in rows)


def test_single_partition_per_day(spark, tmp_path):
    lines = [
        f"0,2020-03-01 23:59:55,{GOOD_VALUES}",
        f"1,2020-03-02 00:00:05,{GOOD_VALUES}",
    ]
    raw_csv = write_csv(tmp_path / "raw.csv", lines)
    out = tmp_path / "bronze"

    run_bronze(raw_csv, out)

    assert (out / "date=2020-03-01").exists()
    assert (out / "date=2020-03-02").exists()
    assert spark.read.parquet(str(out)).count() == 2


def test_no_duplicate_timestamps(spark, tmp_path):
    lines = [
        f"0,2020-03-01 10:00:00,{GOOD_VALUES}",
        f"1,2020-03-01 10:00:00,{GOOD_VALUES}",
    ]
    raw_csv = write_csv(tmp_path / "raw.csv", lines)

    with pytest.raises(ValueError, match="duplicate"):
        run_bronze(raw_csv, tmp_path / "bronze")


def test_bronze_date_range(spark, tmp_path):
    raw_csv = write_csv(tmp_path / "raw.csv", THREE_DAYS)
    out = tmp_path / "bronze"

    run_bronze(raw_csv, out, start="2020-03-02", end="2020-03-03")

    assert read_dates(spark, out) == [date(2020, 3, 2)]


def test_rerun_keeps_days(spark, tmp_path):
    """This is important for later when we want to increment by a day"""
    raw_csv = write_csv(tmp_path / "raw.csv", THREE_DAYS)
    out = tmp_path / "bronze"

    run_bronze(raw_csv, out)  # first run: all three days
    run_bronze(raw_csv, out, start="2020-03-02", end="2020-03-03")  # rerun one day

    expected = [date(2020, 3, 1), date(2020, 3, 2), date(2020, 3, 3)]
    assert read_dates(spark, out) == expected
    assert spark.read.parquet(str(out)).count() == 3


def test_bronze_fails_loud(spark, tmp_path):
    lines = [f"0,2020-03-01 10:00:00,{BAD_VALUES}"]
    raw_csv = write_csv(tmp_path / "raw.csv", lines)

    with pytest.raises(Py4JJavaError, match="MALFORMED_RECORD"):
        run_bronze(raw_csv, tmp_path / "bronze")


def test_bronze_skip_empty(spark, tmp_path):
    raw_csv = write_csv(tmp_path / "raw.csv", THREE_DAYS)
    out = tmp_path / "bronze"

    run_bronze(raw_csv, out, start="2026-11-28", end="2026-11-29")  # a day with no rows -> no error

    assert not out.exists()  # nothing, becauase data is from 2020
