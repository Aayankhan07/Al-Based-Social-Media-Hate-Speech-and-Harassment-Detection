FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HHD_HOME=/app

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends git build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY policy ./policy
COPY config ./config
COPY eval ./eval
COPY scripts ./scripts

# CPU-only torch keeps the image small; psycopg for the Postgres service in docker-compose.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu . "psycopg[binary]>=3.1"

RUN mkdir -p /app/data /app/models
VOLUME ["/app/data", "/app/models"]

EXPOSE 8000

# Bind all interfaces inside the container; `hhd api` refuses to do so with the default token.
CMD ["hhd", "api", "--host", "0.0.0.0", "--port", "8000"]
