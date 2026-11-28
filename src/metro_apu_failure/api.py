from datetime import datetime
from functools import cache

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from metro_apu_failure.gold import add_load_starts, make_windows
from metro_apu_failure.mlflow_utils import Model, set_tracking_uri
from metro_apu_failure.silver import add_quality_flags
from metro_apu_failure.spark import get_spark
from metro_apu_failure.train import FEATURES, MODEL_NAME

app = FastAPI(title="Metro APU failure detection")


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


@cache
def get_model() -> Model:
    """Load the latest model once and keep it in cache."""
    set_tracking_uri()
    model = Model()
    model.load_model_from_mlflow(MODEL_NAME)
    return model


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
