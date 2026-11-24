import pyspark.sql.functions as F
from pyspark.sql import DataFrame

from metro_apu_failure import config


def to_bronze(
    raw: DataFrame, digital: tuple[str, ...] = config.DATA.digital
) -> DataFrame:
    """Drop the row counter, cast digital signals to int and add the partition date."""
    return (
        raw.drop("idx")
        .withColumns({column: F.col(column).cast("int") for column in digital})
        .withColumn("date", F.to_date("timestamp"))
    )
