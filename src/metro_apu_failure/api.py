import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime

import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge, Histogram, Info
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from metro_apu_failure import config
from metro_apu_failure.gold import add_load_starts, make_windows
from metro_apu_failure.mlflow_utils import MODEL_NAME, Model, check_model_version, set_tracking_uri
from metro_apu_failure.silver import add_quality_flags
from metro_apu_failure.spark import get_spark

logging.basicConfig(level=config.SETTINGS.log_level, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class Reading(BaseModel):
    timestamp: datetime
    TP2: float
    TP3: float
    H1: float
    DV_pressure: float
    Reservoirs: float
    Oil_temperature: float
    Motor_current: float
    COMP: int
    LPS: int


class PredictRequest(BaseModel):
    readings: list[Reading] = Field(min_length=1, max_length=1000, description="List of readings to predict on")


_model: Model | None = None  # cached model, loaded when succesful reload
RELOAD_INTERVAL_SECS = config.SETTINGS.reload_interval_secs
APP_NAME = "metro"
MAX_MISSING = pd.Timedelta(
    seconds=30
)  # window is still complete if the last reading is at most 30 seconds before the window end


def poll_for_new_champion(stop: threading.Event) -> None:
    """Every interval, switch to a new champion if there is one. Returns error if reload fails, does not stop API"""
    while not stop.wait(RELOAD_INTERVAL_SECS):
        try:
            reload_champion()
        except Exception:
            logger.exception("polling reload failed, keeping the current model")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"starting metro API in {config.SETTINGS.app_env} environment")
    stop = threading.Event()
    threading.Thread(target=poll_for_new_champion, args=(stop,), daemon=True).start()
    yield  # the app runs here
    stop.set()


app = FastAPI(title="Metro APU failure detection", lifespan=lifespan)

Instrumentator(excluded_handlers=["/health", "/metrics", "/ready"]).instrument(app, metric_namespace=APP_NAME).expose(
    app
)

model_info = Info(f"{APP_NAME}_model", "Model version info")

prediction_counter = Counter(f"{APP_NAME}_predictions_total", "Total number of predictions made", labelnames=["pred"])
for pred in ("failure", "no_failure"):
    prediction_counter.labels(pred=pred)

data_quality_counter = Counter(f"{APP_NAME}_data_quality", "Data quality issue counter", labelnames=["quality_issue"])
data_quality_counter.labels(quality_issue="insufficient_data")

average_loading_histogram = Histogram(
    f"{APP_NAME}_average_loading_ratio",
    "Average share of loading time",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

max_reading_gap_histogram = Histogram(
    f"{APP_NAME}_max_reading_gap_seconds",
    "Largest time between sensor readings",
    buckets=[5, 8, 9, 10, 11, 12, 15, 20, 30, 60, 300, 900, 3600],
)

probability_gauge = Gauge(f"{APP_NAME}_failure_probability", "Failure prob latest prediction")
window_end_gauge = Gauge(f"{APP_NAME}_window_end_timestamp_seconds", "end time of latest window")
oil_temperature_gauge = Gauge(f"{APP_NAME}_oil_temperature", "Mean oil temperature of the latest window")
threshold_gauge = Gauge(f"{APP_NAME}_alarm_threshold", "Alarm threshold for failure probability")


@app.get("/")
def root():
    return {"message": "Metro APU failure detection API!"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """check if the model is actually ready!"""
    return {"status": "ready", "model_version": get_model_or_503().version}


def load_champion() -> Model:
    """Load the champion model from MLflow and return it."""
    set_tracking_uri()
    model = Model()
    model.load_model_from_mlflow(MODEL_NAME)
    return model


def get_model() -> Model:
    """Return the cached model, or load it if not yet loaded."""
    global _model
    if _model is None:
        _model = load_champion()
    model_info.info({"version": str(_model.version), "model_name": MODEL_NAME})
    threshold_gauge.set(_model.threshold)
    return _model


def get_model_or_503() -> Model:
    """return the model or a 503 error if no model is available."""
    try:
        return get_model()
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"no model available: {error}") from error


def reload_champion() -> dict:
    """Reload the latest model after new one has been trained AND registered in MLFLOW
    Make sure to only replace the model once the new model is loaded!"""
    global _model
    previous_version = _model.version if _model else None
    set_tracking_uri()
    latest_version = check_model_version(MODEL_NAME)
    if latest_version == previous_version:
        logger.info(f"No new model available (current version {latest_version})")

        return {"status": "no_change", "version": latest_version}
    new_model = load_champion()
    _model = new_model
    model_info.info({"version": str(_model.version), "model_name": MODEL_NAME})
    threshold_gauge.set(_model.threshold)
    logger.info(f"Reloaded model version {latest_version} (previous version {previous_version})")
    return {"status": "reloaded", "current_version": _model.version, "previous_version": previous_version}


@app.post("/reload_model")
def reload_model() -> dict:
    current_version = _model.version if _model else None
    try:
        return reload_champion()
    except Exception as error:
        raise HTTPException(
            status_code=503, detail=f"reload failed: {error}, still serving version {current_version}"
        ) from error


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    """Score the latest 60-minute window of the given readings."""
    rows = [reading.model_dump() for reading in request.readings]

    gaps = pd.Series([row.timestamp for row in request.readings]).sort_values().diff().dt.total_seconds()
    if gaps.notna().any():
        max_reading_gap_histogram.observe(float(gaps.max()))

    readings = get_spark().createDataFrame(pd.DataFrame(rows))
    windows = make_windows(add_load_starts(add_quality_flags(readings))).toPandas()

    # the last completed window that ends at the first 5-minute mark after the last reading
    last = max(reading.timestamp for reading in request.readings)  # last reading
    window_end = (pd.Timestamp(last) + MAX_MISSING).floor("5min")
    window_end_gauge.set(window_end.timestamp())
    current = windows[windows["window_end"] == window_end]  # the window that ends at that mark

    if current.empty or not current["is_usable"].iloc[0]:  # if there is no usable window, return insufficient_data
        logger.warning(f"Insufficient data for window ending at {window_end}")
        data_quality_counter.labels(quality_issue="insufficient_data").inc()
        return {"window_end": window_end.isoformat(), "status": "insufficient_data"}

    model = get_model_or_503()
    average_loading_histogram.observe(current["avg_loading"].iloc[0])
    oil_temperature_gauge.set(float(current["avg_Oil_temperature"].iloc[0]))
    probability, failure = model.predict(current[config.FEATURES])
    probability_gauge.set(float(probability))
    prediction_counter.labels(pred="failure" if failure else "no_failure").inc()
    return {
        "window_end": window_end.isoformat(),
        "status": "ok",
        "probability": probability,
        "failure": failure,
    }
