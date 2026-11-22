.PHONY: setup lint format test

setup:
	uv sync
# 	uv run nbstripout --install ## deciding later if I will keep notebooks

lint:
	uv run ruff check .
	uv run ruff format --check . 

format:
	uv run ruff check . --fix
	uv run ruff format .

test:
	uv run pytest --cov