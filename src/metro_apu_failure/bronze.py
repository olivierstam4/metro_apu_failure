import pyspark.sql.functions as F
from pyspark.sql import DataFrame

from metro_apu_failure import config
from metro_apu_failure.spark import get_spark


def to_bronze(
    raw: DataFrame, digital: tuple[str, ...] = config.DATA.digital
) -> DataFrame:
    """Drop the row counter, cast digital signals to int and add the partition date."""
    return (
        raw.drop("idx")
        .withColumns({column: F.col(column).cast("int") for column in digital})
        .withColumn("date", F.to_date("timestamp"))
    )


def run_bronze(raw_path: str, output_path: str, start: str, end: str) -> None:
    """Read raw CSV, convert to bronze and write to parquet."""
    spark = get_spark()
    raw = spark.read.csv(
        raw_path, header=True, schema=config.DATA.raw_schema, mode="FAILFAST"
    )
    bronze = to_bronze(raw)
    raw = config.get_spark().read.csv(raw_path, header=True, inferSchema=True)
    bronze = to_bronze(raw)
    if start is not None:
        bronze = bronze.filter(F.col("date") >= F.lit(start))
    if end is not None:
        bronze = bronze.filter(F.col("date") < F.lit(end))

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
