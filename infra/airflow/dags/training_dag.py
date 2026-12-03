import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.providers.http.operators.http import HttpOperator
from docker.types import Mount

default_args = {
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

dag = DAG(
    "metro_training",
    default_args=default_args,
    schedule="0 3 * * 1",  # run it every monday at 3 am (so data processing is done, also with winter time)
    start_date=datetime(2026, 11, 1, tzinfo=ZoneInfo("Europe/Amsterdam")),
    is_paused_upon_creation=False,
    catchup=False,
)


training_set = DockerOperator(
    task_id="create_training_set",
    docker_url="unix://var/run/docker.sock",
    image="metro-apu-failure:latest",
    command="python -m metro_apu_failure.pipeline --step training_set",
    network_mode="infra_default",
    environment={"MLFLOW_TRACKING_URI": "http://mlflow:5000", "DATA_ROOT": "/app/data"},
    mounts=[Mount(source=os.environ["HOST_DATA_DIR"], target="/app/data", type="bind")],
    mount_tmp_dir=False,
    dag=dag,
)

train = DockerOperator(
    task_id="train",
    docker_url="unix://var/run/docker.sock",
    image="metro-apu-failure:latest",
    command="python -m metro_apu_failure.pipeline --step train",
    network_mode="infra_default",
    environment={"MLFLOW_TRACKING_URI": "http://mlflow:5000", "DATA_ROOT": "/app/data"},
    mounts=[Mount(source=os.environ["HOST_DATA_DIR"], target="/app/data", type="bind")],
    mount_tmp_dir=False,
    dag=dag,
)

reload_api = HttpOperator(
    task_id="reload_api",
    http_conn_id="metro_api",
    endpoint="/reload_model",
    method="POST",
    dag=dag,
)

training_set >> train >> reload_api
