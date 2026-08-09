# Contributing

Thanks for contributing to `tool-augmented-foundation-model`. This guide covers how to set up the repo locally and verify your changes.

## Repository setup

### Prerequisites

- Python **3.11+** (see `.python-version`)
- [uv](https://docs.astral.sh/uv/) for dependency management
- [Docker](https://www.docker.com/) (optional, for containerized runs and local Postgres)
- [pre-commit](https://pre-commit.com/) (installed via project dependencies)

### Clone and install dependencies

```bash
git clone <repository-url>
cd tool-augmented-foundation-model
uv sync
```

### Environment variables

Create a `.env` file in the project root (it is gitignored). Example:

```bash
# App
HTTP_SERVER_PORT=8000
WORKER_PER_CORE=1

# Postgres (used by docker-compose)
DB_USER=tool_augmented_foundation_model
DB_PASSWORD=<your-password>
DB_NAME=tool_augmented_foundation_model

# pgAdmin (optional, for local DB UI)
PGADMIN_EMAIL=<your-email>
PGADMIN_PASSWORD=<your-password>

# Celery (Redis broker and result backend)
CELERY_BROKER_URL=redis://localhost:6379/0
CELERY_RESULT_BACKEND=redis://localhost:6379/0
```

`GlobalConfig` loads these values at startup via `python-dotenv`.

### Run infrastructure services

Start Postgres, Redis, and pgAdmin:

```bash
make infra
# or: docker compose up -d db redis pgadmin
```

- Postgres: `localhost:5432`
- Redis: `localhost:6379`
- pgAdmin: `http://localhost:5050`

### Run the application locally

Use Make targets in separate terminals:

```bash
make server     # FastAPI app on http://localhost:8000
make worker     # Celery worker
make scheduler  # Celery Beat (periodic tasks)
make flower     # Flower monitoring UI on http://localhost:5555
```

In Cursor/VS Code, use **Command+Shift+P → Tasks: Run Task**:

- **Run application** — starts server, worker, and scheduler in separate terminals
- **Run Flower** — starts the Celery monitoring UI

Or run the server directly:

```bash
uv run python -m server.src.main
uv run uvicorn server.src.main:create_app --factory --host 0.0.0.0 --port 8000 --reload
```

Verify the health endpoint:

```bash
curl http://localhost:8000/health
# {"status":"healthy"}
```

API docs are available at `http://localhost:8000/docs`.

### Run with Docker

Build and run the server image:

```bash
docker build -t tool-augmented-foundation-model .
docker run -p 8000:8000 tool-augmented-foundation-model
```

Then query:

```bash
curl http://localhost:8000/health
```

### Run database services (optional)

If you only need Postgres/pgAdmin without Redis:

```bash
docker compose up -d db pgadmin
```

### Run tests

```bash
uv run pytest server/test/
```

Integration tests for the health endpoint live in `server/test/integration_test/test_health_endpoint.py`.

### Pre-commit hooks

Install hooks once after cloning:

```bash
uv run pre-commit install
```

Hooks run linting, formatting, pytest, and mypy. Run manually with:

```bash
uv run pre-commit run --all-files
```

## Deployment

### Publish image to GHCR

Trigger manually from GitHub Actions → **Deploy** → **Run workflow**.

The workflow builds the Docker image and pushes to:

- `ghcr.io/ntgbaoo/tool-augmented-foundation-model:latest`
- `ghcr.io/ntgbaoo/tool-augmented-foundation-model:<commit-sha>`

### Run on EC2

1. Install Docker and Docker Compose on the EC2 instance.
1. Copy `docker-compose.prod.yml` to the server (e.g. `~/app/`).
1. Create `~/app/.env` with at least:

```bash
APP_IMAGE=ghcr.io/ntgbaoo/tool-augmented-foundation-model:latest
HTTP_SERVER_PORT=8000
DB_USER=tool_augmented_foundation_model
DB_PASSWORD=<your-password>
DB_NAME=tool_augmented_foundation_model
CELERY_BROKER_URL=redis://redis:6379/0
CELERY_RESULT_BACKEND=redis://redis:6379/0
```

4. Log in to GHCR and start services:

```bash
cd ~/app
echo <GITHUB_PAT> | docker login ghcr.io -u <github-username> --password-stdin
docker compose -f docker-compose.prod.yml pull
docker compose -f docker-compose.prod.yml up -d
curl http://localhost:8000/health
```

EC2 SSH deploy from GitHub Actions is prepared in `.github/workflows/deploy.yaml` but commented out until secrets are configured.

## Development workflow

1. Create a branch named `<issue-number>-<short-description>`.
1. Make your changes and add tests where appropriate.
1. Run `uv run pytest server/test/` and pre-commit checks.
1. Open a pull request using the template in `.github/pull_request_template.md`.
