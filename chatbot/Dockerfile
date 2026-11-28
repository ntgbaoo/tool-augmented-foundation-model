# Build with chatbot/ as the context (pyproject.toml and uv.lock live here):
#   docker build -f chatbot/Dockerfile -t tool-augmented-foundation-model chatbot
FROM python:3.11-slim

# torch-scatter has no PyG wheel for torch 2.13 CPU yet; uv builds from sdist.
# opencv-python (via ultralytics/FastSAM) needs X11/GL libs even in a headless API.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        g++ \
        libglib2.0-0 \
        libgl1 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libxcb1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Image layout matches the repo so `import chatbot.src` and the default
# paths `chatbot/config` and `chatbot/pretrain_models` keep working.
WORKDIR /opt/app
COPY pyproject.toml uv.lock .python-version chatbot/
COPY src chatbot/src
COPY config chatbot/config

WORKDIR /opt/app/chatbot
RUN uv sync --frozen --no-cache

WORKDIR /opt/app
ENV PYTHONPATH=/opt/app
CMD ["/opt/app/chatbot/.venv/bin/uvicorn", "chatbot.src.main:create_app", "--factory", "--port", "8000", "--host", "0.0.0.0"]
