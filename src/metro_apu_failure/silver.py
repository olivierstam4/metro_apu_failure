from pathlib import Path

import pyspark.sql.functions as F
from pyspark.sql import DataFrame, Window

from metro_apu_failure import config
from metro_apu_failure.config import QualityConfig
from metro_apu_failure.spark import get_spark

FLAGS = ["dt", "gap_before", "in_warmup", "is_frozen", "is_valid"]


def add_quality_flags(
    df: DataFrame,
    quality: QualityConfig = config.QUALITY,
    analog: tuple[str, ...] = config.DATA.analog,
) -> DataFrame:
    """add gap flags to data, next step from bronze
    Only look back so fresh data works coming from an api.
    """
    window = Window.orderBy("ts")
    upto = window.rowsBetween(Window.unboundedPreceding, Window.currentRow)
    seconds = df.withColumn("ts", F.col("timestamp").cast("long"))
    seconds = seconds.withColumn("dt", F.col("ts") - F.lag("ts").over(window))

    seconds = seconds.withColumn(
        "gap_before", F.coalesce(F.col("dt") > quality.gap_secs, F.lit(True))
    )

    long_gap = F.coalesce(F.col("dt") > quality.long_gap_secs, F.lit(True))
    seconds = seconds.withColumn(
        "last_long_gap",
        F.last(F.when(long_gap, F.col("ts")), ignorenulls=True).over(upto),
    )
    seconds = seconds.withColumn(
        "in_warmup", (F.col("ts") - F.col("last_long_gap")) < quality.warmup_secs
    )

    changed = F.lit(False)
    for column in analog:
        changed = changed | (F.col(column) != F.lag(column).over(window))
    seconds = seconds.withColumn("changed", F.coalesce(changed, F.lit(True)))

    seconds = seconds.withColumn(
        "last_change",
        F.last(F.when(F.col("changed"), F.col("ts")), ignorenulls=True).over(upto),
    )
    seconds = seconds.withColumn(
        "is_frozen", (F.col("ts") - F.col("last_change")) >= quality.frozen_secs
    )

    seconds = seconds.withColumn("is_valid", ~F.col("is_frozen") & ~F.col("in_warmup"))

    return seconds.select(*df.columns, *FLAGS)


def _in_range(df: DataFrame, start: str | None, end: str | None) -> DataFrame:
    """Keep rows whose date is in [start, end). None means no limit."""
    if start is not None:
        df = df.filter(F.col("date") >= F.lit(start))
    if end is not None:
        df = df.filter(F.col("date") < F.lit(end))
    return df


def run_silver(
    bronze_path: str | Path = config.PATHS.bronze,
    output_path: str | Path = config.PATHS.silver,
    start: str | None = None,
    end: str | None = None,
    quality: QualityConfig = config.QUALITY,
) -> None:
    """Read bronze -> add quality flags -> make silver."""
    spark = get_spark()
    bronze = spark.read.parquet(str(bronze_path))

    lookback = max(quality.long_gap_secs + quality.warmup_secs, quality.frozen_secs)
    history = _in_range(bronze, None, end)
    if start is not None:
        start_secs = F.lit(start).cast("timestamp").cast("long")
        history = history.filter(
            F.col("timestamp").cast("long") >= start_secs - lookback
        )

    silver = _in_range(add_quality_flags(history, quality), start, end)

    expected = _in_range(bronze, start, end).count()
    actual = silver.count()
    if actual != expected:
        raise ValueError(
            f"silver has {actual} rows but bronze has {expected} for [{start}, {end})"
        )

    (
        silver.write.mode("overwrite")
        .option("partitionOverwriteMode", "dynamic")
        .partitionBy("date")
        .parquet(str(output_path))
    )
