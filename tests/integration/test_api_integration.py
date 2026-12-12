import httpx


def test_ready_and_seeded(model_version):
    response = httpx.get("http://localhost:8000/ready", timeout=10)
    assert response.status_code == 200
    assert response.json()["model_version"] == model_version


def test_predict_on_window(api_url, model_version, predict_payload):
    response = httpx.post(f"{api_url}/predict", json=predict_payload, timeout=60)
    assert response.status_code == 200, response.text
    prediction = response.json()
    assert prediction["status"] == "ok"
    assert prediction["window_end"] == "2020-07-15T13:30:00"
    assert 0 <= prediction["probability"] <= 1
