import pyspark.sql.functions as F
from pyspark.sql import DataFrame, Window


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
