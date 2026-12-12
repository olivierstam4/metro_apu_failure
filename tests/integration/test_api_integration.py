import httpx
import pytest
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

pytestmark = pytest.mark.integration


def test_ready_and_seeded(model_version, api_url):
    response = httpx.get(f"{api_url}/ready", timeout=10)
    assert response.status_code == 200
    assert response.json()["model_version"] == model_version


def test_predict_on_window(api_url, model_version, predict_payload):
    metrics_before = httpx.get(f"{api_url}/metrics", timeout=5).text
    response = httpx.post(f"{api_url}/predict", json=predict_payload, timeout=60)
    assert response.status_code == 200, response.text
    prediction = response.json()
    assert prediction["status"] == "ok"
    assert prediction["window_end"] == "2020-07-15T13:30:00"
    assert 0 <= prediction["probability"] <= 1

    metrics_after = httpx.get(f"{api_url}/metrics", timeout=5).text
    count_before = sum(
        float(line.split()[-1]) for line in metrics_before.splitlines() if line.startswith("metro_predictions_total{")
    )
    count_after = sum(
        float(line.split()[-1]) for line in metrics_after.splitlines() if line.startswith("metro_predictions_total{")
    )

    assert count_after == count_before + 1
    assert f'metro_model_info{{model_name="metro-apu-failure",version="{model_version}"}} 1.0' in metrics_after


def test_prediction_metrics(api_url, model_version, predict_payload):
    httpx.post(f"{api_url}/predict", json=predict_payload, timeout=60).raise_for_status()
    metrics = httpx.get(f"{api_url}/metrics").text
    assert "metro_predictions_total{" in metrics
    assert f'metro_model_info{{model_name="metro-apu-failure",version="{model_version}"}} 1.0' in metrics


def test_pushgateway(pushgateway_url):
    registry = CollectorRegistry()
    gauge = Gauge("metro_drift_psi", "PSI against training windows", ["feature"], registry=registry)
    gauge.labels(feature="integration_test").set(0.25)
    push_to_gateway(pushgateway_url, job="drift", registry=registry)

    metrics = httpx.get(f"{pushgateway_url}/metrics").text
    assert 'metro_drift_psi{feature="integration_test",instance="",job="drift"} 0.25' in metrics
