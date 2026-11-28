"""Small helpers around MLflow: where to find it, and how to load the champion model."""

import os

import mlflow
import mlflow.sklearn
import pandas as pd


def set_tracking_uri() -> None:
    """Use the MLflow server in MLFLOW_TRACKING_URI, or the local mlflow.db file."""
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))


class Model:
    """The champion model and the threshold it was evaluated with."""

    def load_model_from_mlflow(self, model_name: str, alias: str = "champion") -> None:
        client = mlflow.MlflowClient()
        version = client.get_model_version_by_alias(model_name, alias)
        self.threshold = float(client.get_run(version.run_id).data.params["threshold"])
        self.model = mlflow.sklearn.load_model(f"models:/{model_name}/{version.version}")

    def predict(self, features: pd.DataFrame) -> tuple[float, bool]:
        """Failure probability for one window, and whether it crosses the threshold."""
        probability = float(self.model.predict_proba(features)[0][1])
        return probability, probability > self.threshold
