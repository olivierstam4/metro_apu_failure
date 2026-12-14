import random
import threading
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from metro_apu_failure import api
from metro_apu_failure.config import FEATURES

client = TestClient(api.app)


def make_readings(minutes: int) -> list[dict]:
    """Fake readings every 10 seconds for the given number of minutes, starting 15 July 2020 12:00."""
    start = datetime(2020, 7, 15, 12, 0)
    readings = []
    for i in range(minutes * 6):
        readings.append(
            {
                "timestamp": (start + timedelta(seconds=10 * i)).isoformat(),
                "TP2": random.randint(0, 8),  # keeps changing, so no row counts as frozen
                "TP3": 9.0,
                "H1": 8.5,
                "DV_pressure": 0.0,
                "Reservoirs": 9.0,
                "Oil_temperature": 60.0,
                "Motor_current": 2.0,
                "COMP": 1,
                "LPS": 0,
            }
        )
    return readings


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_reject_empty():
    response = client.post("/predict", json={"readings": []})

    assert response.status_code == 422


@pytest.mark.usefixtures("spark")  # reuse the test Spark session from conftest.py
def test_predict_60_minutes_too_little():
    with patch("metro_apu_failure.api.get_model") as get_model:
        response = client.post("/predict", json={"readings": make_readings(60)})

    assert response.status_code == 200
    assert response.json() == {"window_end": "2020-07-15T13:00:00", "status": "insufficient_data"}
    get_model.assert_not_called()  # this is mostly for lint to pass


@pytest.mark.usefixtures("spark")
def test_predict_90_minutes_scores_the_last_window():
    with patch("metro_apu_failure.api.get_model") as get_model:
        get_model.return_value.predict.return_value = (0.9, True)  # mock the return
        response = client.post("/predict", json={"readings": make_readings(90)})

    assert response.status_code == 200
    assert response.json() == {
        "window_end": "2020-07-15T13:30:00",
        "status": "ok",
        "probability": 0.9,
        "failure": True,
    }
    features = get_model.return_value.predict.call_args.args[0]
    assert list(features.columns) == FEATURES
    assert len(features) == 1


@pytest.mark.usefixtures("spark")
def test_predict_scores_the_last_complete_window():
    with patch("metro_apu_failure.api.get_model") as get_model:
        get_model.return_value.predict.return_value = (0.1, False)
        get_model.return_value.version = "7"
        response = client.post("/predict", json={"readings": make_readings(87)})

    assert response.json()["window_end"] == "2020-07-15T13:25:00"


@pytest.mark.usefixtures("spark")
def test_predict_without_model_gives_503():
    with patch("metro_apu_failure.api.get_model", side_effect=RuntimeError("mlflow down")):
        response = client.post("/predict", json={"readings": make_readings(90)})

    assert response.status_code == 503
    assert "no model available" in response.json()["detail"]


def test_ready_with_model():
    with patch("metro_apu_failure.api.get_model", return_value=Mock(version="7")):
        response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "model_version": "7"}


def test_not_ready_without_model():
    with patch("metro_apu_failure.api.get_model", side_effect=RuntimeError("mlflow down")):
        response = client.get("/ready")

    assert response.status_code == 503


def test_reload_with_new_model():
    old = Mock(version="1", threshold=0.5)
    new = Mock(version="2", threshold=0.2)
    with (
        patch.object(api, "_model", old),
        patch("metro_apu_failure.api.check_model_version", return_value="2"),
        patch("metro_apu_failure.api.load_champion", return_value=new),
    ):
        response = client.post("/reload_model")
        assert api._model is new
        assert response.json() == {"status": "reloaded", "current_version": "2", "previous_version": "1"}
        assert REGISTRY.get_sample_value("metro_alarm_threshold") == 0.2


def test_check_threshold():
    with (
        patch.object(api, "_model", None),
        patch("metro_apu_failure.api.load_champion", return_value=Mock(version="7", threshold=0.3)),
    ):
        api.get_model()
        assert REGISTRY.get_sample_value("metro_alarm_threshold") == 0.3


def test_reload_same_model():
    old = Mock(version="13")
    with (
        patch.object(api, "_model", old),
        patch("metro_apu_failure.api.check_model_version", return_value="13"),
        patch("metro_apu_failure.api.load_champion") as load_champion,
    ):
        response = client.post("/reload_model")
        assert api._model is old

    assert response.json() == {"status": "no_change", "version": "13"}
    load_champion.assert_not_called()


def test_reload_failed_reload():
    old = Mock(version="13")
    with (
        patch.object(api, "_model", old),
        patch("metro_apu_failure.api.check_model_version", return_value="14"),
        patch("metro_apu_failure.api.load_champion", side_effect=RuntimeError("mlflow down")),
    ):
        response = client.post("/reload_model")
        assert api._model is old

    assert response.status_code == 503
    assert "still serving version 13" in response.json()["detail"]


def test_polling_keeps_going_after_a_failed_reload():
    stop = threading.Event()
    calls = []

    def fake_reload():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("mlflow down")
        stop.set()

    with (
        patch("metro_apu_failure.api.reload_champion", side_effect=fake_reload),
        patch.object(api, "RELOAD_INTERVAL_SECS", 0),
    ):
        api.poll_for_new_champion(stop)

    assert len(calls) == 2
