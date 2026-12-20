# Build with model_service/ as the context:
#   docker build -f model_service/Dockerfile -t model-service model_service
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /opt/app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-cache

COPY src model_service/src
ENV PYTHONPATH=/opt/app
CMD ["/opt/app/.venv/bin/uvicorn", "model_service.src.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8001"]
