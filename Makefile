.PHONY: setup lint format test data pipeline docker-build up down train logs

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

up:
	docker compose -f infra/docker-compose.yaml up -d --build
down:
	docker compose -f infra/docker-compose.yaml down
train:
	docker compose -f infra/docker-compose.yaml run --rm pipeline
logs:
	docker compose -f infra/docker-compose.yaml logs -f app