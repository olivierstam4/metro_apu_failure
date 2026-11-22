.PHONY: setup lint format test data

setup:
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check . 

format:
	uv run ruff check . --fix
	uv run ruff format .

test:
	uv run pytest --cov

data:
	uv run python scripts/download_data.py