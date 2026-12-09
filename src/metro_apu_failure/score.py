import logging
from pathlib import Path

import pyspark.sql.functions as F

from metro_apu_failure import config
from metro_apu_failure.config import FEATURES
from metro_apu_failure.mlflow_utils import MODEL_NAME, Model, set_tracking_uri
from metro_apu_failure.spark import get_spark

logger = logging.getLogger(__name__)

TIME_FORMAT = "yyyy-MM-dd HH:mm:ss"


def score_day(
    gold_path: str | Path = config.PATHS.gold,
    output_path: str | Path = config.PATHS.predictions,
    start: str | None = None,
    end: str | None = None,
) -> None:
    """Score the data in gold_path and write the predictions to output_path."""
    spark = get_spark()
    gold = spark.read.parquet(str(gold_path)).filter(F.col("is_usable"))

    if start is not None:
        gold = gold.filter(F.col("date") >= F.lit(start).cast("date"))
    if end is not None:
        gold = gold.filter(F.col("date") < F.lit(end).cast("date"))

    # make sure pandas and spark use the same timezone
    windows = gold.select(F.date_format("window_end", TIME_FORMAT).alias("window_end"), *FEATURES).toPandas()
    if windows.empty:
        logging.info("No windows to score")
        return

    set_tracking_uri()
    model = Model()
    model.load_model_from_mlflow(MODEL_NAME)
    probabilities, failures = model.predict_batch(windows[FEATURES])

    predictions = windows[["window_end"]].assign(
        probability=probabilities.astype(float),
        failure=failures.astype(bool),
        model_version=str(model.version),  # track by what model preds were made
    )
    (
        spark.createDataFrame(predictions)  # convert back to spark
        .withColumn("window_end", F.to_timestamp("window_end", TIME_FORMAT))
        .withColumn("date", F.to_date("window_end"))
        .write.mode("overwrite")
        .option("partitionOverwriteMode", "dynamic")
        .partitionBy("date")
        .parquet(str(output_path))
    )
    logger.info(f"scored {len(predictions)} windows with model version {model.version}")
