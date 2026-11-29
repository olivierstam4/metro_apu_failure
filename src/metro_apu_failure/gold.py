from pathlib import Path

import pyspark.sql.functions as F
from pyspark.sql import DataFrame, Window

from metro_apu_failure import config
from metro_apu_failure.spark import get_spark


def add_load_starts(df: DataFrame) -> DataFrame:
    """Mark start of loading phase ( COMP = 0 is loading)
    Only looking back because we can then combine it with live data.
    Loading only starts if two rows in a row load and does not stop
    when there is one row that is not loading (errors in data).
    """
    window = Window.orderBy("timestamp")
    start = (
        (F.lag("COMP", 2).over(window) == 1)  # idle two rows back
        & (F.lag("COMP", 1).over(window) == 0)  # loading one row back
        & (F.col("COMP") == 0)  # also loading now
        & (~F.col("gap_before"))
    )
    return df.withColumn("load_start", F.coalesce(start, F.lit(False)).cast("int"))


def make_windows(df: DataFrame, window: config.WindowConfig = config.WINDOW) -> DataFrame:
    """Make windows of data for gold layer. Each window is a row in the output.
    Only use valid rows for the aggregation."""
    valid_rows = df.filter(F.col("is_valid"))

    windows = valid_rows.groupBy(F.window("timestamp", window.length, window.stride).alias("window")).agg(
        F.count("*").alias("n_valid_rows"),  # number of valid rows in the window
        F.avg((F.col("COMP") == 0).cast("int")).alias("avg_loading"),  # % of rows that are loading
        F.sum("load_start").alias("n_load_starts"),  # number of load starts in the window
        F.avg("TP2").alias("avg_TP2"),  # average compressor pressure
        F.max("TP2").alias("max_TP2"),  # maximum compressor pressure
        F.avg("Reservoirs").alias("avg_Reservoirs"),  # average reservoir pressure
        F.min("Reservoirs").alias("min_Reservoirs"),  # minimum reservoir pressure
        F.stddev("Reservoirs").alias("std_Reservoirs"),  # with leak this is probably flat
        F.avg("DV_pressure").alias("avg_DV_pressure"),  # should be around 2 bar during failure
        F.avg("Oil_temperature").alias("avg_Oil_temperature"),  # high if compressor is on all the time
        F.max("Oil_temperature").alias("max_Oil_temperature"),
        F.avg("Motor_current").alias("avg_Motor_current"),
        F.max("LPS").alias("max_LPS"),  # 1 is low pressure.
    )

    return (
        windows.select(
            F.col("window.start").alias("window_start"),  # start of the window
            F.col("window.end").alias("window_end"),  # moment of prediction
            "*",  # keep all the cols
        )
        .drop("window")  # drop the window column, we have start and end now
        .withColumn("is_usable", F.col("n_valid_rows") >= window.min_valid_rows)  # tag as usable if enough valid rows
    )


def run_gold(
    silver_path: str | Path = config.PATHS.silver,
    output_path: str | Path = config.PATHS.gold,
    window: config.WindowConfig = config.WINDOW,
    start: str | None = None,
    end: str | None = None,
) -> None:
    """Read silver, build windows and write gold partitioned by the date of window_end."""
    spark = get_spark()
    silver = spark.read.parquet(str(silver_path))
    if start is not None:
        silver = silver.filter(F.col("date") >= F.date_sub(F.lit(start).cast("date"), 1))
    if end is not None:
        silver = silver.filter(F.col("date") < F.lit(end).cast("date"))

    gold = make_windows(add_load_starts(silver), window).withColumn("date", F.to_date("window_end"))
    if start is not None:
        gold = gold.filter(F.col("date") >= F.lit(start).cast("date"))
    if end is not None:
        gold = gold.filter(F.col("date") < F.lit(end).cast("date"))

    gold = make_windows(add_load_starts(silver), window).withColumn("date", F.to_date("window_end"))
    gold.write.mode("overwrite").option("partitionOverwriteMode", "dynamic").partitionBy("date").parquet(
        str(output_path)
    )
