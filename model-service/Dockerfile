# Build with model-service/ as the context:
#   docker build -f model-service/Dockerfile -t model-service model-service
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /opt/app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-cache

COPY src src
ENV PYTHONPATH=/opt/app
CMD ["/opt/app/.venv/bin/uvicorn", "src.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8001"]
