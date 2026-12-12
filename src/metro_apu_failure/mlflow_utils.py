"""Small helpers around MLflow: where to find it, and how to load the champion model."""

import mlflow
import mlflow.sklearn
import pandas as pd

from metro_apu_failure.config import config

MODEL_NAME = "metro-apu-failure"


def set_tracking_uri() -> None:
    """Use the MLflow server in MLFLOW_TRACKING_URI, or the local mlflow.db file."""
    mlflow.set_tracking_uri(config.SETTINGS.mlflow_tracking_uri)


class Model:
    """The champion model and the threshold it was evaluated with."""

    def load_model_from_mlflow(self, model_name: str, alias: str = "champion") -> None:
        client = mlflow.MlflowClient()
        version = client.get_model_version_by_alias(model_name, alias)
        self.version = version.version
        self.threshold = float(client.get_run(version.run_id).data.params["threshold"])
        self.model = mlflow.sklearn.load_model(f"models:/{model_name}/{version.version}")

    def predict_batch(self, features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Failure probability for a batch of windows, and whether it crosses the threshold."""
        probabilities = self.model.predict_proba(features)[:, 1]
        return probabilities, probabilities > self.threshold

    def predict(self, features: pd.DataFrame) -> tuple[float, bool]:
        """Failure probability for one window, and whether it crosses the threshold."""
        probabilities, failures = self.predict_batch(features)
        return float(probabilities[0]), bool(failures[0])


def check_model_version(model_name: str, alias: str = "champion") -> str:
    """Return the version of the model registered in MLflow under the given alias."""
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(model_name, alias)
    return version.version
