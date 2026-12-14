
```bash
# setup:
make docker-up
docker compose -f infra/docker-compose.yaml exec airflow airflow backfill create --dag-id metro_daily --from-date 2020-07-10 --to-date 2020-07-16 --max-active-runs 1
make cluster-up
kubectl scale deployment metro-app-deployment --replicas=2
kubectl get pods
uv run python scripts/send_request.py

# If PSI is empty
docker compose -f infra/docker-compose.yaml run --rm pipeline python -m metro_apu_failure.pipeline --step drift --date 2020-07-16

# actual demo
uv run python scripts/replay.py
docker compose -f infra/docker-compose.yaml stop app
# wait for bit more than a minute to see alert firing
docker compose -f infra/docker-compose.yaml start app
API_URL=http://localhost:8001/predict uv run python scripts/replay.py --start "2020-07-15 12:00" --end "2020-07-15 16:00"
kubectl get pods -w
kubectl delete pod (copy paste $)

make cluster-down
make docker-down
```
