from pyspark.sql import SparkSession


def get_spark(app_name: str = "metro-apu-failure", master: str = "local[*]") -> SparkSession:
    """Get SparkSession with UTC timezone, specify app_name and master as needed"""
    spark = (
        SparkSession.builder.master(master).appName(app_name).config("spark.sql.session.timeZone", "UTC").getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")  # get rid of INFO logs from Spark
    return spark
