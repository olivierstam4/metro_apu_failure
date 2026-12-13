# Setup

Setup a fresh clone, then run every command from the repo root.

## 1. Prerequisites
- Git
- UV
- make
- Java 17+
- Docker Desktop
- Kind

Make sure to give Docker sufficient memory (safe should be 12 gb)

## 2. Clone (skip if downloaded from zip)

```bash
git clone https://github.com/olivierstam4/metro_apu_failure.git
cd metro_apu_failure
```
## 3. Install environment

```bash
make setup 
```

## 4. Download dataset

This might take a while, if interupted remove the downloaded data and restart. Will end with a confirmation.
```bash
make data
```

## 5. Check local setup

```bash
make lint
make test
make pipeline
```

## 6. Create local environment file

In [/infra](../infra/) create .env and fill in the following information:

```bash
POSTGRES_USER=metro
POSTGRES_PASSWORD=choose-a-password
POSTGRES_DB=mlflow
HOST_DATA_DIR=$(pwd)/data
```

This can also be found in [.env.example](../infra/.env.example)

## 7. Start docker and train the first model

```bash
make docker-up
make train
```

The API will start without a model. It checks for a new champion model every 60s, so give it a minute 
| Service | URL | Notes |
|---------|-----|-------|
| API | http://localhost:8000/docs | `/health` = alive, `/ready` = model loaded |
| MLflow | http://localhost:5001 | |
| Airflow | http://localhost:8080 ||
| Grafana | http://localhost:3000 | user:admin / pswd: admin|
| Prometheus | http://localhost:9090 | |
| Pushgateway | http://localhost:9091 | |
| Alertmanager | http://localhost:9093 | |

Quick check:

```bash
curl localhost:8000/health
curl localhost:8000/ready
uv run python scripts/send_request.py
```

## 8. Airflow

Open http://localhost:8080 and backfill a week in DAG or use this command:

```bash
docker compose -f infra/docker-compose.yaml exec airflow \
  airflow backfill create --dag-id metro_daily \
  --from-date 2020-07-10 --to-date 2020-07-16 --max-active-runs 1
```

Unless you have an insane amount of ram, use one active run...
Look at the UI how progress is going, this might take anywhere from 10-20 minuntes (depending on your laptop, Mac M4 takes 10 min)

## 9. Kubernetes

If docker is up:

```bash
make cluster-up
kubectl get pods
kubectl scale deployment metro-app-deployment --replicas=2
API_URL=http://localhost:8001/predict uv run python scripts/send_request.py
```

## 10. Integration tests

Run integration tests on their own stack. (stop the main first and let integration take care of the rest.)

```bash
make docker-down
make integration
```

## 11. Shut everything down


```bash
make cluster-down
make docker-down
```

To wipe everything, including the volumes:

```bash
docker compose -f infra/docker-compose.yaml down -v
```