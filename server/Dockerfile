# Build from the repo root. pyproject.toml and uv.lock live there, not in server/.
#   docker build -f server/Dockerfile -t tool-augmented-foundation-model .
FROM python:3.11-slim

# torch-scatter has no PyG wheel for torch 2.13 CPU yet; uv builds from sdist.
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

# Install uv.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Copy the application into the container.
COPY . /server

# Install the application dependencies.
WORKDIR /server
RUN uv sync --frozen --no-cache

# Run the application.
CMD ["/server/.venv/bin/uvicorn", "server.src.main:create_app", "--factory", "--port", "8000", "--host", "0.0.0.0"]
