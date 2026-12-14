TAG := $(shell git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M%S)
.PHONY: setup lint format test data pipeline docker-build docker-up docker-down train logs cluster-up cluster-down integration-up integration-down integration

setup:
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check . 

format:
	uv run ruff check . --fix-only
	uv run ruff format .

test:
	uv run pytest --cov -m "not integration"

data:
	uv run python scripts/download_data.py

pipeline:
	uv run python -m metro_apu_failure.pipeline

docker-build:
	docker build -f infra/build/Dockerfile -t metro-apu-failure:$(TAG) -t metro-apu-failure:latest .

docker-up:
	docker compose -f infra/docker-compose.yaml up -d --build

docker-down:
	docker compose -f infra/docker-compose.yaml down

train:
	docker compose -f infra/docker-compose.yaml run --rm pipeline

logs:
	docker compose -f infra/docker-compose.yaml logs -f app

cluster-up: docker-build
	kind create cluster --name metro --config infra/k8s/kind-config.yaml
	kind load docker-image metro-apu-failure:$(TAG) --name metro
	kubectl apply -f infra/k8s/configmap.yaml -f infra/k8s/deployment.yaml -f infra/k8s/service.yaml
	kubectl set image deployment/metro-app-deployment metro-app-container=metro-apu-failure:$(TAG)


cluster-down:
	kind delete cluster --name metro

integration-up:
	docker compose -p metro-test -f infra/docker-compose.yaml --env-file config/env/test.env up -d --build --wait postgres mlflow app prometheus_push_gateway

integration-down:
	docker compose -p metro-test -f infra/docker-compose.yaml --env-file config/env/test.env down -v

integration: integration-up
	uv run pytest tests/integration -m integration
	$(MAKE) integration-down
