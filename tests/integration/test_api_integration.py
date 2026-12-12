import httpx


def test_ready_and_seeded(model_version):
    response = httpx.get("http://localhost:8000/ready", timeout=10)
    assert response.status_code == 200
    assert response.json()["model_version"] == model_version
