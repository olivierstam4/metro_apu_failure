.PHONY: setup lint format test data pipeline docker-build docker-up docker-down train logs cluster-up cluster-down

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
	uv run pytest --cov

data:
	uv run python scripts/download_data.py

pipeline:
	uv run python -m metro_apu_failure.pipeline

docker-build:
	docker build -f infra/build/Dockerfile -t metro-apu-failure .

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
	kind load docker-image metro-apu-failure:latest --name metro
	kubectl apply -f infra/k8s/configmap.yaml -f infra/k8s/deployment.yaml -f infra/k8s/service.yaml

cluster-down:
	kind delete cluster --name metro