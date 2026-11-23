from pyspark.sql import SparkSession


def get_spark(
    app_name: str = "Metro_APU_Failure", master: str = "local[*]"
) -> SparkSession:
    return (
        SparkSession.builder.master(master)
        .appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
