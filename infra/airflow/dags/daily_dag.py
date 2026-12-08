import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.timetables.interval import CronDataIntervalTimetable
from docker.types import Mount

default_args = {
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

dag = DAG(
    "metro_daily",
    default_args=default_args,
    schedule=CronDataIntervalTimetable("0 0 * * *", timezone="UTC"),  # every day at midnight process the data
    start_date=datetime(2020, 2, 1, tzinfo=ZoneInfo("UTC")),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,
)

bronze = DockerOperator(
    task_id="bronze",
    docker_url="unix://var/run/docker.sock",
    image="metro-apu-failure:latest",
    command="python -m metro_apu_failure.pipeline --step bronze --date {{ ds }}",
    network_mode="infra_default",
    environment={"MLFLOW_TRACKING_URI": "http://mlflow:5000", "DATA_ROOT": "/app/data"},
    mounts=[Mount(source=os.environ["HOST_DATA_DIR"], target="/app/data", type="bind")],
    mount_tmp_dir=False,
    dag=dag,
)

silver = DockerOperator(
    task_id="silver",
    docker_url="unix://var/run/docker.sock",
    image="metro-apu-failure:latest",
    command="python -m metro_apu_failure.pipeline --step silver --date {{ ds }}",
    network_mode="infra_default",
    environment={"MLFLOW_TRACKING_URI": "http://mlflow:5000", "DATA_ROOT": "/app/data"},
    mounts=[Mount(source=os.environ["HOST_DATA_DIR"], target="/app/data", type="bind")],
    mount_tmp_dir=False,
    dag=dag,
)

gold = DockerOperator(
    task_id="gold",
    docker_url="unix://var/run/docker.sock",
    image="metro-apu-failure:latest",
    command="python -m metro_apu_failure.pipeline --step gold --date {{ ds }}",
    network_mode="infra_default",
    environment={"MLFLOW_TRACKING_URI": "http://mlflow:5000", "DATA_ROOT": "/app/data"},
    mounts=[Mount(source=os.environ["HOST_DATA_DIR"], target="/app/data", type="bind")],
    mount_tmp_dir=False,
    dag=dag,
)

score = DockerOperator(
    task_id="score",
    docker_url="unix://var/run/docker.sock",
    image="metro-apu-failure:latest",
    command="python -m metro_apu_failure.pipeline --step score --date {{ ds }}",
    network_mode="infra_default",
    environment={"MLFLOW_TRACKING_URI": "http://mlflow:5000", "DATA_ROOT": "/app/data"},
    mounts=[Mount(source=os.environ["HOST_DATA_DIR"], target="/app/data", type="bind")],
    mount_tmp_dir=False,
    dag=dag,
)

drift = DockerOperator(
    task_id="drift",
    docker_url="unix://var/run/docker.sock",
    image="metro-apu-failure:latest",
    command="python -m metro_apu_failure.pipeline --step drift --date {{ ds }}",
    network_mode="infra_default",
    environment={
        "MLFLOW_TRACKING_URI": "http://mlflow:5000",
        "PUSHGATEWAY_URL": "http://prometheus_push_gateway:9091",
        "DATA_ROOT": "/app/data",
    },
    mounts=[Mount(source=os.environ["HOST_DATA_DIR"], target="/app/data", type="bind")],
    mount_tmp_dir=False,
    dag=dag,
)

bronze >> silver >> gold >> [score, drift]
