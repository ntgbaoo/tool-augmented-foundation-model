# Contributing

Thanks for contributing to `tool-augmented-foundation-model`. This guide covers how to set up the repo locally and verify your changes.

## Repository setup

### Prerequisites

- Python **3.11+** (see `chatbot/.python-version` and `model_service/.python-version`)
- [uv](https://docs.astral.sh/uv/) for Python dependency management
- Node.js **24** for the client (matches the client Docker image and CI)
- [Docker](https://www.docker.com/) for local Postgres, Redis, and pgAdmin
- [pre-commit](https://pre-commit.com/) (installed via project dependencies)

### Services

The repo runs as three local projects. Each Python service has its own uv project, env file, Compose file, and database.

| Service         | Role                                                                                                    | HTTP   | Postgres | Redis  |
| --------------- | ------------------------------------------------------------------------------------------------------- | ------ | -------- | ------ |
| `chatbot`       | Chat API and its Celery worker. The UI calls this service.                                              | `8000` | `5432`   | `6379` |
| `model_service` | Inference service. This slice serves `GET /health`, owns a `job` table, and runs its own Celery worker. | `8001` | `5433`   | `6380` |
| `frontend`      | Vite UI.                                                                                                | `5173` | —        | —      |

The chatbot still answers chat on its own. It does not call model-service yet. Celery workers are host processes (`make chatbot-worker`, `make model-service-worker`). A production Compose file runs the API and the worker from the same image by changing the container command. pgAdmin is shared and starts with the chatbot infrastructure.

### Clone and install dependencies

```bash
git clone <repository-url>
cd tool-augmented-foundation-model
uv sync --directory chatbot
uv sync --directory model_service
npm install --prefix frontend
```

### Project layout

Root files shared by the services are the Makefile and git hooks. Python dependencies, Compose, and the env template live inside each service directory.

```text
.
├── Makefile                         # make chatbot, make model-service, make chatbot-infra, ...
├── docker-compose.yml               # shared pgAdmin
├── chatbot/                         # chat API, worker, Redis, and Postgres
│   ├── docker-compose.yml
│   ├── docker-compose.prod.yml
│   ├── env-template.txt             # copy to chatbot/.env
│   ├── pyproject.toml
│   ├── uv.lock
│   ├── Dockerfile
│   ├── src/
│   └── test/
├── model_service/                   # inference API, worker, Redis, and Postgres
│   ├── docker-compose.yml           # local Redis and Postgres
│   ├── docker-compose.prod.yml      # API and worker from one image
│   ├── env-template.txt             # copy to model_service/.env
│   ├── pyproject.toml
│   ├── uv.lock
│   ├── Dockerfile
│   └── src/                         # controller, db, service, tasks
└── frontend/                        # Vite + React UI (JavaScript)
    ├── Dockerfile
    ├── package.json
    ├── vite.config.js               # @ alias -> src/
    ├── .env.example                 # VITE_API_BASE_URL
    └── src/
```

Ruff and mypy run on `chatbot/` and `model_service/`. Pytest runs on `chatbot/` only. ESLint runs on `frontend/`.

### Environment variables

Each service loads only its own env file. The same key names (`DB_PORT`, `CELERY_BROKER_URL`) mean different ports in each file.

Chatbot reads `chatbot/.env`:

```bash
cp chatbot/env-template.txt chatbot/.env
```

Model-service reads `model_service/.env`:

```bash
cp model_service/env-template.txt model_service/.env
```

Fill in database user, password, and database name in both files. See [`chatbot/env-template.txt`](../chatbot/env-template.txt) and [`model_service/env-template.txt`](../model_service/env-template.txt).

Chatbot keys:

| Variable                | Description                                                                          |
| ----------------------- | ------------------------------------------------------------------------------------ |
| `HTTP_SERVER_PORT`      | FastAPI port (default `8000`)                                                        |
| `CORS_ALLOWED_ORIGINS`  | Comma-separated browser origins (default `http://localhost:5173`)                    |
| `WORKER_PER_CORE`       | Uvicorn workers per CPU core (default `1`)                                           |
| `LOG_LEVEL`             | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` (default `DEBUG`)                 |
| `DB_HOST`               | Postgres host (default `localhost`)                                                  |
| `DB_PORT`               | Postgres port (default `5432`)                                                       |
| `DB_USER`               | Postgres user                                                                        |
| `DB_PASSWORD`           | Postgres password                                                                    |
| `DB_NAME`               | Postgres database name                                                               |
| `PGADMIN_EMAIL`         | pgAdmin login email (optional, local docker-compose)                                 |
| `PGADMIN_PASSWORD`      | pgAdmin login password (optional)                                                    |
| `CELERY_BROKER_URL`     | Redis broker URL (default `redis://localhost:6379/0`)                                |
| `CELERY_RESULT_BACKEND` | Celery result backend URL                                                            |
| `PROMPT_MAX_LENGTH`     | Max prompt length (default `1000`)                                                   |
| `APP_IMAGE`             | Container image for deploy (e.g. GHCR)                                               |
| `GOOGLE_API_KEY`        | Google Gemini API key for LLM calls                                                  |
| `EMBEDDING_CONFIG_PATH` | YAML with embedding `provider` and `model` (default `chatbot/config/embedding.yaml`) |

Model-service keys, in `model_service/.env`:

| Variable                | Description                                        |
| ----------------------- | -------------------------------------------------- |
| `HTTP_SERVER_PORT`      | FastAPI port (default `8001`)                      |
| `LOG_LEVEL`             | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |
| `DB_HOST`               | Postgres host (default `localhost`)                |
| `DB_PORT`               | Postgres host port (default `5433`)                |
| `DB_USER`               | Postgres user                                      |
| `DB_PASSWORD`           | Postgres password                                  |
| `DB_NAME`               | Postgres database name                             |
| `CELERY_BROKER_URL`     | Redis broker (default `redis://localhost:6380/0`)  |
| `CELERY_RESULT_BACKEND` | Celery result backend (default same as the broker) |

Set `LOG_LEVEL=INFO` (or `WARNING`) to hide debug logs. Default is `DEBUG`, which shows all levels.

#### LangSmith tracing (optional)

Add these to `chatbot/.env` to trace LangChain LLM calls in [LangSmith](https://smith.langchain.com):

| Variable             | Description                                             |
| -------------------- | ------------------------------------------------------- |
| `LANGSMITH_TRACING`  | Set to `true` to enable tracing                         |
| `LANGSMITH_API_KEY`  | API key from LangSmith → Settings → API Keys            |
| `LANGSMITH_PROJECT`  | Project name in LangSmith                               |
| `LANGSMITH_ENDPOINT` | Optional; defaults to `https://api.smith.langchain.com` |

Example:

```bash
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=<your-langsmith-api-key>
LANGSMITH_PROJECT=<your-project-name>
```

LangChain reads these from the environment when the server or Celery worker starts. Restart `make chatbot` after updating `chatbot/.env`.

Leave `LANGSMITH_TRACING` unset or set to `false` for local dev without LangSmith. Do not commit API keys.

### Run infrastructure services

Chatbot Postgres, Redis, and pgAdmin:

```bash
make chatbot-infra
```

- Postgres: `localhost:5432`
- Redis: `localhost:6379`
- pgAdmin: `http://localhost:5050`

Model-service Postgres and Redis:

```bash
cp model_service/env-template.txt model_service/.env
make model-service-infra
```

- Postgres: `localhost:5433`
- Redis: `localhost:6380`

pgAdmin is one UI for both databases. Register a **second server** for model-service. The chatbot server (`localhost:5432`) only lists the chatbot databases.

- Mac pgAdmin app: host `localhost`, port `5433`, maintenance database `model_service`.
- pgAdmin container at `http://localhost:5050`: host `host.docker.internal`, port `5433`, maintenance database `model_service`.

Use `DB_USER` and `DB_PASSWORD` from `model_service/.env`. The `job` table is under that database after the API or worker has started once.

### Run the application locally

Use Make targets in separate terminals:

```bash
make chatbot              # API on http://localhost:8000 and the Celery worker. Ctrl+C stops both.
make chatbot-scheduler    # Celery Beat (periodic tasks)
make chatbot-flower       # Flower monitoring UI on http://localhost:5555
make model-service        # API on http://localhost:8001. Creates the job table on startup.
make model-service-worker # Celery worker for model-service. Uses Redis on port 6380.
make frontend             # Vite dev server on http://localhost:5173
```

`make chatbot-worker` starts the chatbot worker alone. `make chatbot-api` starts the chatbot API alone. Run `make model-service` and `make model-service-worker` in separate terminals.

`make frontend` runs `npm run dev` in `frontend/`. It does not start the API. Copy the client env file once (`cp frontend/.env.example frontend/.env`), run `make chatbot` in another terminal, then open http://localhost:5173. The placeholder page calls `GET /health`. The API allows that origin through `CORS_ALLOWED_ORIGINS` (restart `make chatbot` after changing it).

The dev server picks up UI file changes on its own. Stop it with Ctrl+C.

In Cursor/VS Code, use **Command+Shift+P → Tasks: Run Task**:

- **Run application** — starts the chatbot API, worker, and scheduler in separate terminals
- **Start model service** — starts the model-service API
- **Start model service worker** — starts the model-service Celery worker
- **Start chatbot flower** — starts the Celery monitoring UI

Or run the server directly:

```bash
uv run --project chatbot python -m chatbot.src.main
```

To auto-restart on file changes during development, add `--reload` to the uvicorn command.

Verify the health endpoints:

```bash
curl http://localhost:8000/health
curl http://localhost:8001/health
# {"status":"healthy"}
```

The model-service worker is ready when its log prints `celery@... ready`. Confirm the job table:

```bash
docker exec model-service-db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "\d job"'
```

Chatbot API docs are at `http://localhost:8000/docs`. Model-service docs are at `http://localhost:8001/docs`.

### Reset NetworkX function embeddings

`get_networkX_relevant_function` searches the pgvector table of allowlisted NetworkX docs. That index is **not** built on startup. After Postgres is up and `make chatbot` is running, rebuild it:

```bash
curl -X POST http://localhost:8000/embedding/reset
# {"status":"resetted"}
```

This runs in the **API process** (Celery worker is not required). It embeds every allowlisted NetworkX function doc with the model in `chatbot/config/embedding.yaml` and replaces the vector table. `GOOGLE_API_KEY` must be set. The call can take several minutes and may retry on Gemini `429` quota errors.

Re-run the same `POST` when:

- The vector table is empty (first local setup, or a new Postgres volume)
- You change `EMBEDDING_CONFIG_PATH` / `chatbot/config/embedding.yaml` (provider or model)
- The NetworkX allowlist of supported functions changes

Override the YAML path in `chatbot/.env` if needed:

```bash
EMBEDDING_CONFIG_PATH=chatbot/config/embedding.yaml
```

### Run with Docker

Build and run the chatbot image:

```bash
docker build -f chatbot/Dockerfile -t tool-augmented-foundation-model chatbot
docker run -p 8000:8000 tool-augmented-foundation-model
```

Build the model-service image from `model_service/`:

```bash
docker build -f model_service/Dockerfile -t model-service model_service
```

`model_service/docker-compose.prod.yml` runs the API and the Celery worker from that one image. Stop the local `model-service-db` and `model-service-redis` containers first. Those Compose files reuse the same container names. Inside the prod network the app uses `model-service-db:5432` and `redis://model-service-redis:6379/0`. The local `model_service/.env` keeps the host ports `5433` and `6380`.

You do not need the client image for local dev (`make frontend`) or for an S3 deploy. S3 serves the static `frontend/dist` files from `npm run build`. The image is only for running the UI as a container:

```bash
docker build -t tool-augmented-foundation-model-frontend frontend
docker run -p 8080:80 tool-augmented-foundation-model-frontend
```

Then query:

```bash
curl http://localhost:8000/health
```

### Run database services (optional)

If you only need Postgres without Redis:

```bash
docker compose --env-file chatbot/.env -f chatbot/docker-compose.yml up -d chatbot-db
docker compose --env-file chatbot/.env -f docker-compose.yml up -d pgadmin
```

### Run tests

```bash
uv run --project chatbot pytest chatbot/test/
```

Coverage is enforced at 90% via `chatbot/pyproject.toml`. To generate a local HTML report:

```bash
uv run --project chatbot pytest chatbot/test/ --cov-report=html
open chatbot/.build/htmlcov/index.html
```

Integration tests for the health endpoint live in `chatbot/test/integration_test/test_health_endpoint.py`.

### Generate test media artifacts

For manual testing of multimodal tools (`audio_to_text`, `image_segmentation`, and future CSV tools), generate sample media locally. The `artifacts/` directory is **gitignored** — do not commit generated payloads (especially large base64 JSON files).

Generate all default fixtures and a Postman-ready `/prompt` body:

```bash
make artifacts
# or: uv run --project chatbot python chatbot/scripts/generate_test_artifacts.py
```

This writes to `artifacts/test-media/`:

| File                   | Purpose                                     |
| ---------------------- | ------------------------------------------- |
| `test-speech.wav`      | Sample audio for speech-to-text             |
| `test-image.png`       | Sample image for segmentation               |
| `test-data.csv`        | Sample tabular data                         |
| `postman_payload.json` | Full request body with base64-encoded media |

On macOS, speech audio uses built-in `say` + `afconvert`. On other platforms, a short synthetic WAV is generated instead.

Custom output directory or prompt:

```bash
uv run --project chatbot python chatbot/scripts/generate_test_artifacts.py \
  --output artifacts/test-media \
  --prompt "Transcribe the audio and describe the image"
```

Encode media for `POST /prompt`:

```bash
# Entire folder (writes postman_payload.json inside the folder)
uv run --project chatbot python chatbot/scripts/encode_media.py artifacts/test-media --prompt "Transcribe this audio"

# Single audio file only
uv run --project chatbot python chatbot/scripts/encode_audio.py artifacts/test-media/test-speech.wav --json
```

Use `postman_payload.json` (or the `--json` output) as the request body in Postman or curl against `POST /prompt` while `make chatbot` is running.

**Notes:**

- `encode_media.py` expects a **directory**, not a single file path.
- For mp3/m4a/webm, install ffmpeg locally (`brew install ffmpeg`) if `librosa` cannot decode the format.
- Expert model weights (Whisper, FastSAM) download automatically on first tool use into `chatbot/pretrain_models/` (also gitignored).

### Pre-commit hooks

Install hooks once after cloning:

```bash
uv run --project chatbot pre-commit install
```

Hooks run linting and formatting for both Python services, pytest and mypy for the chatbot, and mypy for model-service. Run manually with:

```bash
uv run --project chatbot pre-commit run --all-files
```

## Deployment

GitHub Actions (`.github/workflows/deploy.yaml`) deploys the chatbot image and the frontend. Model-service has its own image and `docker-compose.prod.yml`, and this workflow does not publish or start that service yet.

1. Build and push a Docker image to **GHCR**
1. Start the EC2 instance (if stopped)
1. SSH into EC2, install Docker, pull the image, and run `chatbot/docker-compose.prod.yml`

Trigger: **Actions → Deploy → Run workflow** (manual only).

______________________________________________________________________

### Step 1: Create an EC2 instance (one-time)

1. AWS Console → **EC2 → Launch instance**
1. **Name:** e.g. `tool-augmented-foundation-model-dev`
1. **AMI:** Ubuntu Server **or** Amazon Linux (see SSH user below)
1. **Instance type:** `t3.micro` (or `t3.small` if memory is tight)
1. **Key pair:** Create a new key pair → download the `.pem` file
   - Store it locally (e.g. `env/tool-augmented-foundation-model.pem`)
   - **Never commit** `.pem` files to git
1. **Network settings → Security group:** allow inbound:
   - **SSH (22)** — restrict to your IP if possible
   - **Custom TCP (8000)** — for the API (restrict while testing if possible)
1. **Storage:** 8 GiB gp3 is enough for dev
1. **Launch instance**

After launch, note:

| Value           | Where to find it                                                   |
| --------------- | ------------------------------------------------------------------ |
| **Instance ID** | EC2 → Instances → e.g. `i-0123456789abcdef0`                       |
| **Public IP**   | Instance details (changes on stop/start unless you use Elastic IP) |
| **Region**      | Top-right of AWS Console, e.g. `us-east-1`                         |

**SSH user (`EC2_USER` secret):**

| AMI                   | `EC2_USER` |
| --------------------- | ---------- |
| Ubuntu                | `ubuntu`   |
| Amazon Linux 2 / 2023 | `ec2-user` |

Test SSH locally (optional):

```bash
chmod 400 env/tool-augmented-foundation-model.pem
ssh -i env/tool-augmented-foundation-model.pem <EC2_USER>@<EC2_PUBLIC_IP>
```

______________________________________________________________________

### Step 2: Create an IAM user for GitHub Actions

The deploy workflow needs AWS credentials to **start** the EC2 instance and read its public IP.

1. AWS Console → **IAM → Users → Create user**
1. **User name:** e.g. `github-actions-deploy`
1. **Do not** enable AWS Management Console access
1. **Permissions → Create policy → JSON** — replace `i-XXXXXXXXX` with your instance ID:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "ec2:StartInstances",
      "Resource": "arn:aws:ec2:REGION:ACCOUNT_ID:instance/i-XXXXXXXXX"
    },
    {
      "Effect": "Allow",
      "Action": "ec2:DescribeInstances",
      "Resource": "*"
    }
  ]
}
```

Replace `REGION`, `ACCOUNT_ID`, and `i-XXXXXXXXX` with your values. `DescribeInstances` must use `"Resource": "*"` (AWS does not allow scoping it to a single instance ARN).

Optional tighter describe scope:

```json
{
  "Effect": "Allow",
  "Action": "ec2:DescribeInstances",
  "Resource": "*",
  "Condition": {
    "StringEquals": {
      "ec2:InstanceId": "i-XXXXXXXXX"
    }
  }
}
```

5. Name the policy (e.g. `github-actions-ec2-deploy`) and attach it to the user
1. Open the user → **Security credentials → Access keys → Create access key**
1. Use case: **Application running outside AWS**
1. Save both values (secret is shown **once**):

| IAM output        | GitHub secret           |
| ----------------- | ----------------------- |
| Access key ID     | `AWS_ACCESS_KEY_ID`     |
| Secret access key | `AWS_SECRET_ACCESS_KEY` |

______________________________________________________________________

### Step 3: Create a GitHub PAT for GHCR

The EC2 instance pulls images from **GHCR**. Private repo packages require a Personal Access Token.

1. GitHub → your profile **Settings → Developer settings → Personal access tokens**
1. Create a token (classic or fine-grained)
1. Required scope: **`read:packages`**
1. Copy the token → this becomes `GHCR_PULL_TOKEN`

After the first image push, optionally link package access:

- GitHub repo → **Packages** → select the container package → **Package settings** → manage repository access

______________________________________________________________________

### Step 4: Enable GitHub Actions permissions

1. Repo → **Settings → Actions → General**
1. **Workflow permissions:** select **Read and write permissions**
1. Save

This allows the workflow to push images to GHCR using `GITHUB_TOKEN` (no secret needed for push).

______________________________________________________________________

### Step 5: Add GitHub repository secrets

1. Repo → **Settings → Secrets and variables → Actions**
1. Click **New repository secret** for each row below

| Secret name             | How to get the value                                                                                               |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `AWS_ACCESS_KEY_ID`     | IAM user → Security credentials → Access key ID (Step 2)                                                           |
| `AWS_SECRET_ACCESS_KEY` | IAM user → Secret access key (shown once at creation)                                                              |
| `AWS_REGION`            | AWS region where EC2 lives, e.g. `us-east-1`                                                                       |
| `EC2_INSTANCE_ID`       | EC2 → Instances → Instance ID, e.g. `i-0abc123...`                                                                 |
| `EC2_USER`              | `ubuntu` (Ubuntu) or `ec2-user` (Amazon Linux)                                                                     |
| `EC2_SSH_KEY`           | Full contents of the downloaded `.pem` file, including `-----BEGIN ... KEY-----` and `-----END ... KEY-----` lines |
| `GHCR_PULL_TOKEN`       | GitHub PAT with `read:packages` (Step 3)                                                                           |
| `DB_PASSWORD`           | Choose any strong password; written to EC2 `.env` for Postgres at deploy time                                      |

**Tips:**

- Secret names are **case-sensitive** and must match exactly
- You cannot view a secret after saving — only update or delete
- Do not put secrets in `.env` in the repo or commit `.pem` files

______________________________________________________________________

### Step 6: Run the deploy workflow

1. Merge/push the deploy workflow to the default branch
1. GitHub → **Actions → Deploy → Run workflow**
1. Wait for both jobs: **build-and-push** and **deploy**
1. Open the URL from the **Print application URL** step:

```text
http://<ec2-public-ip>:8000/health
```

Expected response: `{"status":"healthy"}`

______________________________________________________________________

### What the pipeline does on EC2

On each deploy, `chatbot/scripts/ec2-deploy.sh`:

- Installs Docker on Ubuntu (`apt`) or Amazon Linux (`dnf`/`yum`) if missing
- Writes `~/app/.env` (including `APP_IMAGE`, `DB_PASSWORD`, Celery/Redis URLs)
- Logs in to GHCR
- Runs `docker compose -f chatbot/docker-compose.prod.yml pull && up -d`
- Starts: **chatbot**, **worker**, **scheduler**, **redis**, **postgres**
- Runs `curl -f http://localhost:8000/health`

______________________________________________________________________

### Day-to-day usage (free tier)

| Action                      | What to do                                                  |
| --------------------------- | ----------------------------------------------------------- |
| **Deploy new code**         | Actions → Deploy → Run workflow                             |
| **Stop EC2 to save hours**  | EC2 Console → Stop instance                                 |
| **Deploy again after stop** | Run workflow (it starts the instance automatically)         |
| **New EC2 instance**        | Update `EC2_INSTANCE_ID` (and `EC2_SSH_KEY` if key changed) |

Data on EC2 is ephemeral — stopping or terminating is fine for dev.

______________________________________________________________________

### Troubleshooting

| Problem             | Check                                                                                                            |
| ------------------- | ---------------------------------------------------------------------------------------------------------------- |
| SSH step fails      | Security group allows port 22; correct `EC2_USER` for AMI; `.pem` pasted fully into `EC2_SSH_KEY`                |
| `apt-get not found` | Amazon Linux needs `EC2_USER=ec2-user`; re-run deploy after pulling latest `ec2-deploy.sh`                       |
| `no public IP`      | Instance must be in a public subnet with a public IP assigned                                                    |
| GHCR pull denied    | `GHCR_PULL_TOKEN` has `read:packages`; package linked to repo                                                    |
| Health check fails  | Security group allows port 8000; check logs: `sudo docker compose -f ~/app/chatbot/docker-compose.prod.yml logs` |
| Out of memory       | Use `t3.small` or stop unused containers                                                                         |
| Out of disk         | Run `sudo docker system prune -a` on EC2                                                                         |

## Development workflow

1. Create a branch named `<issue-number>-<short-description>`.
1. Make your changes and add tests where appropriate.
1. Run `uv run --project chatbot pytest chatbot/test/` and pre-commit checks.
1. Open a pull request using the template in `.github/pull_request_template.md`.
