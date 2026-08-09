FROM python:3.12-slim

# Install uv.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Copy the application into the container.
COPY . /server

# Install the application dependencies.
WORKDIR /server
RUN uv sync --frozen --no-cache

# Run the application.
CMD ["/server/.venv/bin/uvicorn", "server.src.main:create_app", "--factory", "--port", "8000", "--host", "0.0.0.0"]
