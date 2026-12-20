# Chatbot

HTTP API for a tool-using chat agent. `POST /prompt/submit` stores the prompt and enqueues a Celery task. `GET /prompt/stream` replays progress as server-sent events.

The API listens on port **8000**. Postgres is on host port **5432** and Redis is on host port **6379**.

## Prerequisites

- Python **3.11** (`chatbot/.python-version`)
- [uv](https://docs.astral.sh/uv/)
- Docker, for local Postgres and Redis
- A Gemini API key
- AWS credentials when a tool publishes media to S3
- Network access on the first tool call that downloads expert-model weights

## Setup

From the repository root:

```bash
uv sync --directory chatbot
cp chatbot/env-template.txt chatbot/.env
```

Fill in `chatbot/.env`. Do not commit it.

| Variable                            | Description                                                                          |
| ----------------------------------- | ------------------------------------------------------------------------------------ |
| `HTTP_SERVER_PORT`                  | API port. Default `8000`.                                                            |
| `WORKER_PER_CORE`                   | Uvicorn workers per CPU core. Default `1`.                                           |
| `LOG_LEVEL`                         | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`. Default `DEBUG`.                 |
| `CORS_ALLOWED_ORIGINS`              | Comma-separated browser origins. Default `http://localhost:5173`.                    |
| `DB_HOST`                           | Postgres host. Default `localhost`.                                                  |
| `DB_PORT`                           | Host port mapped to Postgres. Default `5432`.                                        |
| `DB_USER`                           | Postgres user. Must match the Compose database.                                      |
| `DB_PASSWORD`                       | Postgres password.                                                                   |
| `DB_NAME`                           | Postgres database name.                                                              |
| `PGADMIN_EMAIL`                     | Optional pgAdmin login.                                                              |
| `PGADMIN_PASSWORD`                  | Optional pgAdmin password.                                                           |
| `CELERY_BROKER_URL`                 | Redis broker. Default `redis://localhost:6379/0`.                                    |
| `CELERY_RESULT_BACKEND`             | Celery result backend. Default is the same Redis URL.                                |
| `PROMPT_MAX_LENGTH`                 | Maximum prompt length. Default `1000`.                                               |
| `GOOGLE_API_KEY`                    | Gemini API key used by the agent.                                                    |
| `ORCHESTRATOR_AGENT_RUNTIME_CONFIG` | Registered agent profile. Default `gemini_simple_chain`.                             |
| `EMBEDDING_CONFIG_PATH`             | YAML with the embedding provider and model. Default `chatbot/config/embedding.yaml`. |
| `PRETRAIN_MODELS_PATH`              | Local expert-model weights. Default `chatbot/pretrain_models`.                       |
| `AWS_ACCESS_KEY_ID`                 | Credential used by boto3 when a tool publishes media.                                |
| `AWS_SECRET_ACCESS_KEY`             | Credential used by boto3.                                                            |
| `AWS_REGION`                        | Region of the media bucket.                                                          |
| `S3_BUCKET_NAME`                    | Bucket for published media.                                                          |
| `PUBLISHED_MEDIA_S3_PREFIX`         | Key prefix for published media. Default `local/published_media`.                     |
| `APP_IMAGE`                         | Container image name used by the production Compose file.                            |
| `LANGSMITH_TRACING`                 | Set to `true` to trace LangChain calls. Leave unset for local runs.                  |
| `LANGSMITH_ENDPOINT`                | Optional. Defaults to `https://api.smith.langchain.com`.                             |
| `LANGSMITH_API_KEY`                 | LangSmith API key. Do not commit it.                                                 |
| `LANGSMITH_PROJECT`                 | LangSmith project name.                                                              |

Start Postgres and Redis:

```bash
make chatbot-infra
```

- Postgres: `localhost:5432`
- Redis: `localhost:6379`
- pgAdmin: `http://localhost:5050`

The API creates the prompt, media, and pgvector tables on startup.

## Run

`make chatbot` starts the API and the Celery worker together. Ctrl+C stops both. Run the other processes in their own terminals when you need them:

```bash
make chatbot-api
make chatbot-worker
make chatbot-scheduler
make chatbot-flower
```

- API: http://localhost:8000
- OpenAPI: http://localhost:8000/docs
- Health: `GET /health` returns `{"status":"healthy"}`
- Flower: http://localhost:5555

The worker is ready when its log lists `chatbot.src.tasks.prompt_task.process_prompt_request`.

Submit a prompt, then open the stream with the returned id:

```bash
curl -X POST http://localhost:8000/prompt/submit \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "What is in this note?",
    "fingerprint_id": "local-user",
    "conversation_id": null
  }'
```

```bash
curl -N "http://localhost:8000/prompt/stream?prompt_request_id=<id>"
```

`POST /prompt/submit` returns `prompt_request_id` and `conversation_id`. It does not wait for the model. The stream replays stored events, then follows Redis until `complete_response` or `failed`. Optional `media` items are base64 payloads with kind `image`, `csv`, or `audio`.

The NetworkX function index is not built on startup. After the API is up, rebuild it once:

```bash
curl -X POST http://localhost:8000/embedding/reset
```

That call embeds the allowlisted NetworkX docs into pgvector. It needs `GOOGLE_API_KEY` and can take several minutes. Run it again when the embedding model or the allowlist changes.

## Tools

The agent profile `gemini_simple_chain` uses Gemini and these tools from `ToolRegistry`:

| Tool                                    | What it does                                        |
| --------------------------------------- | --------------------------------------------------- |
| `ImageSegmentationTool`                 | Segments an image with FastSAM.                     |
| `PublishMediaForDisplayTool`            | Uploads an image to S3 and returns a display URL.   |
| `AudioToTextTool`                       | Transcribes attached audio.                         |
| `ClIPViTClassifyImageByLabelTool`       | Classifies an image against caller-supplied labels. |
| `EfficientNetImageClassificationTool`   | Classifies an image with ImageNet labels.           |
| `PreviewCSVMediaTool`                   | Previews rows from an attached CSV.                 |
| `BuildGraphFromCSVTool`                 | Builds a graph from CSV rows.                       |
| `KnowledgeGraphLinkPredictionULTRATool` | Predicts missing links in a knowledge graph.        |
| `GetNetworkXRelevantFunctionTool`       | Searches the NetworkX doc index.                    |
| `NetworkXExecuteTool`                   | Runs an allowlisted NetworkX call.                  |

Expert weights download into `chatbot/pretrain_models` the first time a tool needs them.

## Tests

CI runs the unit tests with a 90% coverage floor:

```bash
uv run --project chatbot pytest chatbot/test/ -q
```

An HTML report is written by adding `--cov-report=html`. Open `chatbot/.build/htmlcov/index.html`.

Adding a tool is described in [CONTRIBUTE.md](CONTRIBUTE.md).
