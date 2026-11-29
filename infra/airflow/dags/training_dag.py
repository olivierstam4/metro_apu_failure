import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from docker.types import Mount

default_args = {
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

dag = DAG(
    "metro_training",
    default_args=default_args,
    schedule="59 23 * * *",
    start_date=datetime(2026, 11, 1, tzinfo=ZoneInfo("Europe/Amsterdam")),
    is_paused_upon_creation=False,
    catchup=False,
)


def pipeline_step(step: str) -> DockerOperator:
    return DockerOperator(
        task_id=step,
        docker_url="unix://var/run/docker.sock",
        command=f"python -m metro_apu_failure.pipeline --step {step}",
        image="metro-apu-failure:latest",
        network_mode="infra_default",
        environment={"MLFLOW_TRACKING_URI": "http://mlflow:5000", "DATA_ROOT": "/app/data"},
        mounts=[Mount(source=os.environ["HOST_DATA_DIR"], target="/app/data", type="bind")],
        mount_tmp_dir=False,
        dag=dag,
    )


(
    pipeline_step("bronze")
    >> pipeline_step("silver")
    >> pipeline_step("gold")
    >> pipeline_step("training_set")
    >> pipeline_step("train")
)
