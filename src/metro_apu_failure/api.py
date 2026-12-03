from datetime import datetime

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from metro_apu_failure.gold import add_load_starts, make_windows
from metro_apu_failure.mlflow_utils import Model, check_model_version, set_tracking_uri
from metro_apu_failure.silver import add_quality_flags
from metro_apu_failure.spark import get_spark
from metro_apu_failure.train import FEATURES, MODEL_NAME

app = FastAPI(title="Metro APU failure detection")
_model: Model | None = None  # cached model, loaded when succesful reload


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


@app.get("/")
def root():
    return {"message": "Metro APU failure detection API!"}


@app.get("/health")
def health():
    return {"status": "ok"}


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
    return _model


@app.post("/reload_model")
def reload_model() -> dict:
    """Reload the latest model after new one has been trained AND registered in MLFLOW
    Make sure to only replace the model once the new model is loaded!"""
    global _model
    previous_version = _model.version if _model else None
    try:
        set_tracking_uri()
        latest_version = check_model_version(MODEL_NAME)
        if latest_version == previous_version:
            return {"status": "no_change", "version": latest_version}
        new_model = load_champion()
    except Exception as error:
        raise HTTPException(
            status_code=503, detail=f"Failed to load new model: {error}, still serving version {previous_version}"
        ) from error
    _model = new_model
    return {"status": "reloaded", "current_version": _model.version, "previous_version": previous_version}


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    """Score the latest 60-minute window of the given readings."""
    rows = [reading.model_dump() for reading in request.readings]
    readings = get_spark().createDataFrame(pd.DataFrame(rows))
    windows = make_windows(add_load_starts(add_quality_flags(readings))).toPandas()

    # the window that ends at the first 5-minute mark after the last reading
    last = max(reading.timestamp for reading in request.readings)  # last reading
    window_end = pd.Timestamp(last).floor("5min") + pd.Timedelta(minutes=5)  # next 5-minute mark
    current = windows[windows["window_end"] == window_end]  # the window that ends at that mark

    if current.empty or not current["is_usable"].iloc[0]:  # if there is no usable window, return insufficient_data
        return {"window_end": window_end.isoformat(), "status": "insufficient_data"}
    probability, failure = get_model().predict(current[FEATURES])
    return {
        "window_end": window_end.isoformat(),
        "status": "ok",
        "probability": probability,
        "failure": failure,
    }
