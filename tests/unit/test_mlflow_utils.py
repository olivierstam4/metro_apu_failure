from unittest import mock
from unittest.mock import patch

import numpy as np

from metro_apu_failure.mlflow_utils import Model, check_model_version


def mock_model(probabilities):
    """Quick fake model so we do not need MLflow"""
    model = Model()
    model.model = mock.Mock()
    model.model.predict_proba.return_value = np.array([[1 - p, p] for p in probabilities])
    model.threshold = 0.5
    model.version = "1"
    model.alias = "champion"
    return model


def test_predict_many_works():
    probabilities, failures = mock_model([0.8, 0.1]).predict_batch(None)

    assert list(probabilities) == [0.8, 0.1]
    assert list(failures) == [True, False]


def test_predict_returns_right_types():
    probability, failure = mock_model([0.8]).predict(None)

    assert (probability, failure) == (0.8, True)
    assert type(probability) is float and type(failure) is bool


def test_check_model_version_mlflowconnection():
    with patch("metro_apu_failure.mlflow_utils.mlflow.MlflowClient") as client:
        client.return_value.get_model_version_by_alias.return_value.version = "2"
        version = check_model_version("metro-apu-failure")

    assert version == "2"
    client.return_value.get_model_version_by_alias.assert_called_once_with("metro-apu-failure", "champion")
