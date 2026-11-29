import logging
from pathlib import Path

import pyspark.sql.functions as F
from pyspark.sql import DataFrame

from metro_apu_failure import config
from metro_apu_failure.spark import get_spark

logger = logging.getLogger(__name__)


def to_bronze(raw: DataFrame, digital: tuple[str, ...] = config.DATA.digital) -> DataFrame:
    """Drop the row counter, cast digital signals to int and add the partition date."""
    return (
        raw.drop("idx")
        .withColumns({column: F.col(column).cast("int") for column in digital})
        .withColumn("date", F.to_date("timestamp"))
    )


def run_bronze(
    raw_path: str | Path = config.PATHS.raw,
    output_path: str | Path = config.PATHS.bronze,
    start: str | None = None,
    end: str | None = None,
) -> None:
    """Read raw CSV, convert to bronze and write parquet partitioned by date.

    Already implemented partitioning by date, for later use in pipeline.
    """
    spark = get_spark()
    raw = spark.read.csv(str(raw_path), header=True, schema=config.DATA.raw_schema, mode="FAILFAST")
    bronze = to_bronze(raw)

    if start is not None:
        bronze = bronze.filter(F.col("date") >= F.lit(start))
    if end is not None:
        bronze = bronze.filter(F.col("date") < F.lit(end))
    if bronze.isEmpty():
        # This is for empty data -> NOT error data. (for dag)
        logger.warning("no raw data for [%s, %s), skipping bronze", start, end)
        return
    # Safeguard against duplicate timestamps if data grows.
    duplicates = bronze.groupBy("timestamp").count().filter("count > 1")
    if not duplicates.isEmpty():
        raise ValueError(f"duplicate timestamps in {raw_path}: {duplicates.first()}")

    (
        bronze.write.mode("overwrite")
        .option("partitionOverwriteMode", "dynamic")
        .partitionBy("date")
        .parquet(str(output_path))
    )
