import json
import time
from pathlib import Path

import httpx
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from metro_apu_failure.config import FEATURES
from metro_apu_failure.mlflow_utils import MODEL_NAME


def get_health(url):
    max = time.time() + 60  # try establishing connection for 60 sec (should be enough)
    while time.time() < max:
        try:
            response = httpx.get(url)
            if response.status_code == 200:
                return response
        except Exception as e:
            print(f"Error occurred while checking health: {e}")
        time.sleep(1)

    pytest.fail(f"No 200 from {url} after 60 seconds")


@pytest.fixture(scope="session")
def api_url():
    return "http://localhost:8000"


def seed_model():
    """Dummy model, same way run_train does"""
    mlflow.set_tracking_uri("http://localhost:5001")
    features = pd.DataFrame(np.random.rand(100, len(FEATURES)), columns=FEATURES)
    labels = np.arange(100) % 2
    model = RandomForestClassifier(n_estimators=5, random_state=42).fit(features, labels)
    with mlflow.start_run(run_name="test_integration"):
        mlflow.log_param("threshold", 0.5)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", info.registered_model_version)
    return str(info.registered_model_version)


@pytest.fixture(scope="session")
def model_version():
    get_health("http://localhost:8000/health")  # Ensure the API is healthy before seeding the model
    version = seed_model()
    response = httpx.post("http://localhost:8000/reload_model", timeout=30)
    assert response.status_code == 200, response.text
    get_health("http://localhost:8000/ready")  # Ensure the model is loaded after seeding
    return version


@pytest.fixture(scope="session")
def predict_payload():
    file = Path(__file__).parent.parent / "fixtures" / "predict_2020-07-15T13-30.json"
    return json.loads(file.read_text())


@pytest.fixture(scope="session")
def pushgateway_url():
    return "http://localhost:9091"
