.PHONY: setup lint format test data pipeline docker-build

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