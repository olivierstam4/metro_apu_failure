FROM python:3.12-slim

RUN apt-get update \
    && apt-get install openjdk-21-jre-headless --yes


COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY config/ config/
COPY scripts/ scripts/
COPY src/ src/
RUN uv sync --locked --no-dev 

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000
CMD ["uvicorn", "metro_apu_failure.api:app", "--host", "0.0.0.0", "--port", "8000"]