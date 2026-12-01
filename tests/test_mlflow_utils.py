from unittest import mock

import numpy as np

from metro_apu_failure.mlflow_utils import Model


def mock_model(probabilities):
    """Quick fake model so we do not need MLflow"""
    model = Model()
    model.model = mock.Mock()
    model.model.predict_proba.return_value = np.array([[1 - p, p] for p in probabilities])
    model.threshold = 0.5
    return model


def test_predict_many_works():
    probabilities, failures = mock_model([0.8, 0.1]).predict_batch(None)

    assert list(probabilities) == [0.8, 0.1]
    assert list(failures) == [True, False]


def test_predict_returns_right_types():
    probability, failure = mock_model([0.8]).predict(None)

    assert (probability, failure) == (0.8, True)
    assert type(probability) is float and type(failure) is bool
