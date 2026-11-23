from pyspark.sql import SparkSession


def get_spark(
    app_name: str = "metro-apu-failure", master: str = "local[*]"
) -> SparkSession:
    """Get SparkSession with UTC timezone, specify app_name and master as needed"""
    return (
        SparkSession.builder.master(master)
        .appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
