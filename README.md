# Metro APU failure detection

This project detects air leaks in the air compressor (APU) of a Porto metro train, using its sensor data (MetroPT-3).
 
Every 5 minutes the system looks at the last hour of sensor readings and decides whether the compressor is failing. When a leak starts, the compressor keeps loading non-stop, gets hot and can't build pressure anymore, and that shows up clearly in the data.

This project is for the course Engineering Production Ready ML/AI Systems, with the focus on the pipeline. The model is a simple solution.

## Quickstart

This project needs Docker Desktop (give it about 12 GB of memory), uv, make, Java 17+, kind and kubectl.
Full instructions are in: [docs/setup.md](docs/setup.md). 
The demo: [docs/demo_commands.md](docs/demo_commands.md).

```bash
make setup      # install all dependencies 
make data       # download the dataset and check it isn't corrupted
``` 
Fill in [.env.example](/infra/.env.example) and rename it to `.env`.

```bash
make docker-up                           # MLflow, API, Airflow and monitoring
make train                               # train and register the first champion
uv run python scripts/send_request.py    # one prediction on real data
make cluster-up                          # the API on a kind cluster (port 8001)
```

## Pipeline 
`make pipeline` (locally) and `make train` (in Docker) run steps 1–5. Steps 6 and 7 run daily in Airflow.
 
1. **Bronze:** reads the raw CSV, fixes the types, and saves it as Parquet (one folder per day).
2. **Silver:** adds quality flags for gaps, warm-up after the train was off, and frozen sensors. Nothing gets deleted, bad rows are only marked.
3. **Gold:** turns the readings into 60-minute windows (a new one every 5 minutes) with 12 features each, like how much of the hour the compressor was loading or how hot the oil got.
4. **Training set:** adds the labels from the failure reports, drops what the model shouldn't learn from (February, recovery periods, unclear episodes), and splits by time: train Mar–May, validation June, test Jul–Aug.
5. **Train:** trains a RandomForest, picks the alarm threshold on June, and registers the model in MLflow. It only becomes `champion` if it detects at least as many test events as the current champion, with no more false alarms per week.
6. **Score (daily):** writes the champion's predictions for one day to `data/predictions/`.
7. **Drift (daily):** compares the last 7 days of windows with the champion's training data and pushes the PSI to Prometheus.

Bronze, silver and gold use PySpark. The training set and the model use pandas and scikit-learn.

## API

| Endpoint | What it does |
|---|---|
| `GET /health` | check if process is running |
| `GET /ready` | is the model loaded? |
| `POST /predict` | score the last hour (send at least 90 minutes) |
| `POST /reload_model` | load the latest champion model |
| `GET /metrics` | Prometheus metrics |

The API also checks for a new champion by itself every `RELOAD_INTERVAL_SECS` seconds.

## Monitoring and alerts

The Grafana dashboard shows the model version, whether the APIs are up, the failure probability, predictions, data quality, the input data (loading, oil temperature, gaps between readings), drift and the firing alerts. A second dashboard, *Metro APU operator view*, is for the maintenance crew: a green or red status and the compressor loading.

| Alert | Fires when |
|---|---|
| `ApiDown` | the Compose API can't be scraped for 1 minute |
| `DataQualityIssues` | more than 0.05 rejected requests per second over 5 minutes |
| `HighPSI` | the weekly PSI of `avg_loading` is above 2.0, the 95th percentile over the training weeks |
| `DriftJobStale` | the drift job hasn't been completed for 25h |

## DTAP

To follow the DTAP rules, the same code can be ran through different configurations. All settings are read from: `Settings` in [`src/metro_apu_failure/config.py`](src/metro_apu_failure/config.py).

| Environment | Where | Start | Config | Image |
|---|---|---|---|---|
| Development | Docker Compose locally | `make docker-up` | `infra/.env` | `metro-apu-failure:latest` |
| Test | Compose project `metro-test`, and in GitHub Actions | `make integration` | `config/env/test.env` | built from the current commit |
| Acceptance | kind cluster `metro` | `make cluster-up` | `infra/k8s/configmap.yaml` | `metro-apu-failure:<git sha>` |
| Production | change acceptance | - | use same as Accaptance with correct routing | Same as acceptance|


## Tests

```bash
make test
make integration
```

- **Unit tests** (`tests/unit/`) cover every pipeline step, the API with a fake model, drift and the config.
- **Integration tests** (`tests/integration/`) run against real MLflow, API and Pushgateway containers.
- **CI** runs lint and unit tests, builds the image with a smoke test, and runs the integration tests on every PR.

## Design decisions

- **Score windows, not single readings.** Data tends to 'flicker' slightly, score a solid amount of data to be sure.
- **Evaluate per failure event, not per window.** We care that a failure is caught, not really what the accuracy for a window is (since some leaks are longer).
- **When to use a new model?** A new model only becomes champion if it detects more test events than the current one, or the same number with no more false alarms per week. Both are evaluated on the same test set.
- **Liveness vs readiness** `/health` says the process is alive, `/ready` says it can serve. Kubernetes restarts a dead pod but only sends traffic to a ready one.
- **Weekly drift, calibrated on training data.** Daily PSI was too noisy (overlapping windows, daily operating patterns), so drift compares a 7-day window with the champion's training data. The threshold is the 95th percentile of PSI over training weeks (2.0). Oil temperature is shown but not alerted on, because it changes with the season.
- **Same feature code online and offline.** The API builds its windows with the same silver and gold functions as the pipeline (`add_quality_flags`, `add_load_starts`, `make_windows`), so serving can't drift away from training.

Data decisions can be found in: [docs/dataset_info.md](docs/dataset_info.md).

## Known limitations

- Prometheus scrapes kind through the NodePort, so the deployment runs 1 replica. In production with more replicas it would scrape between pods, so for thatit would have to run inside the cluster and discover each pod.
- The pods reach MLflow through `host.docker.internal`, in production MLflow would be a service inside the cluster.
- There are quite few failure events in the test period, so the evaluation numbers have some uncertainty
- The data is from 2020 data while Grafana shows current real time, making `DriftJobStale` fire in real time because today's daily runs have no data.
- Airflow runs without authentication in development, definitely change this for production.

## Repository layout

```text
src/metro_apu_failure/     pipeline steps, API, drift and config, one file per step
tests/unit/                unit tests (make test, coverage at least 80%)
tests/integration/         integration tests against the Compose stack (make integration)
tests/fixtures/            90 minutes of real readings from 15 July 2020
infra/build/               Dockerfile
infra/docker-compose.yaml  development and test stack
infra/airflow/dags/        daily and weekly DAGs
infra/k8s/                 kind cluster: ConfigMap, Deployment, Service
infra/telemetry/           Prometheus, alerts, Alertmanager, Grafana dashboard
config/                    failure reports, unclear episodes, env files per environment
scripts/                   dataset download, replay, single request
docs/                      setup, demo commands, dataset findings and decisions
data/                      dataset and pipeline output (download it!)
```

## Data

**MetroPT-3**: 1,5M+ rows of data consisting of 15 attributes for every 10 s from one train's compressor, ranging from February to August 2020.

- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset).
- Failure labels:
  - `config/failures.csv`: the 4 failure reports listed on UCI.
  - `config/failures_expert.csv`: the 21 expert reports in Table II of Davari et al. (2021).

  Several corrections have been made and can be found in the 'note' column.

## References

- Davari, N., Veloso, B., Ribeiro, R. P., & Gama, J. (2021). *MetroPT-3 Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VW3R
- Davari, N., Veloso, B., Ribeiro, R. P., Pereira, P. M., & Gama, J. (2021). Predictive maintenance based on anomaly detection using deep learning for air production unit in the railway industry. *2021 IEEE 8th International Conference on Data Science and Advanced Analytics (DSAA)*. https://doi.org/10.1109/DSAA53316.2021.9564181