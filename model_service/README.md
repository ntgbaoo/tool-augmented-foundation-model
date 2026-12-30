# Model service

HTTP API that runs a registered model and returns the prediction. `POST /inference` stores the request, waits for the Celery worker, and writes the result to Postgres.

The API listens on port **8001**. Postgres is on host port **5433** and Redis is on host port **6380**, so this service can run next to the chatbot.

## Prerequisites

- Python **3.11** (`model_service/.python-version`)
- [uv](https://docs.astral.sh/uv/)
- Docker, for local Postgres and Redis
- AWS credentials that can read and write the inference bucket
- Network access on the first inference call, so Hugging Face can download weights

## Setup

From the repository root:

```bash
uv sync --directory model_service
cp model_service/env-template.txt model_service/.env
```

Fill in `model_service/.env`. The template covers the app, Postgres, Redis, inference, and Lambda deploy.

| Variable                          | Description                                                                                                                       |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `HTTP_SERVER_PORT`                | API port. Default `8001`.                                                                                                         |
| `LOG_LEVEL`                       | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`. Default `DEBUG`.                                                              |
| `DB_HOST`                         | Postgres host. Default `localhost`.                                                                                               |
| `DB_PORT`                         | Host port mapped to Postgres. Default `5433`.                                                                                     |
| `DB_USER`                         | Postgres user. Must match the Compose database.                                                                                   |
| `DB_PASSWORD`                     | Postgres password.                                                                                                                |
| `DB_NAME`                         | Postgres database name.                                                                                                           |
| `CELERY_BROKER_URL`               | Redis broker. Default `redis://localhost:6380/0`.                                                                                 |
| `CELERY_RESULT_BACKEND`           | Celery result backend. Default is the same Redis URL.                                                                             |
| `AWS_ACCESS_KEY_ID`               | Credential used by boto3.                                                                                                         |
| `AWS_SECRET_ACCESS_KEY`           | Credential used by boto3.                                                                                                         |
| `AWS_REGION`                      | Region of the inference bucket, for example `us-east-1`.                                                                          |
| `S3_BUCKET_NAME`                  | Bucket the worker reads images from.                                                                                              |
| `PUBLISHED_MEDIA_S3_PREFIX`       | Optional media prefix. Default `local/published_media`. Integration tests upload under `model-service-integration-test/` instead. |
| `PRETRAIN_MODELS_PATH`            | Local weight directory. Default `model_service/pretrain_models`.                                                                  |
| `LAMBDA_REGISTER_ROLE_ARN`        | Execution role for the fine-tune register Lambda. Required by `deploy_lambdas.py`.                                                |
| `LAMBDA_REGISTER_INFERENCE_IMAGE` | Inference image URI stored on registered model packages.                                                                          |

Do not commit `.env`.

Start Postgres and Redis:

```bash
make model-service-infra
```

- Postgres: `localhost:5433`
- Redis: `localhost:6380`

The API creates `inference_request` and `inference_response` the first time it starts. The worker creates them again on startup if they are missing.

## Run

Use two terminals from the repository root:

```bash
make model-service
make model-service-worker
```

- API: http://localhost:8001
- OpenAPI: http://localhost:8001/docs
- Health: `GET /health` returns `{"status":"healthy"}`

The worker is ready when its log lists:

```text
[tasks]
  . model_service.src.tasks.inference_task.process_inference_request
```

`POST /inference` returns 500 if that task is missing. Restart the worker after pulling task changes.

Stop each process with Ctrl+C. `make model-service-infra` leaves the database and Redis running.

## Deploy Lambda functions

`model_service/scripts/deploy_lambdas.py` creates or updates every Lambda marked with `@register_lambda`. It reads AWS keys and Lambda settings from `model_service/.env`.

Layout:

```text
model_service/src/service/aws_lambda/
├── definitions/     # deploy config classes
├── script/          # handler files zipped to AWS
├── base.py
├── registry.py
└── deployer.py
model_service/scripts/deploy_lambdas.py
```

Each definition points at one handler in `script/`. The AWS function name is the handler file stem, and the handler is `<stem>.handler`. `tafm_register_finetune.py` deploys as function `tafm_register_finetune`.

From the repository root:

```bash
uv run --project model_service python model_service/scripts/deploy_lambdas.py
```

The script prints `Created` or `Updated` for each registered function. Adding another Lambda is described in [CONTRIBUTE.md](CONTRIBUTE.md).

## Available models

| Model id                 | Task                    | Request field                            | Weights                                                    |
| ------------------------ | ----------------------- | ---------------------------------------- | ---------------------------------------------------------- |
| `google/efficientnet-b0` | ImageNet classification | `s3_key` of an image in `S3_BUCKET_NAME` | Downloaded to `model_service/pretrain_models` on first use |

The outer `model_id` and `model_specific_inference_request.model_id` must be the same value.

```bash
curl -X POST http://localhost:8001/inference \
  -H 'Content-Type: application/json' \
  -d '{
    "model_id": "google/efficientnet-b0",
    "origin": "web",
    "model_specific_inference_request": {
      "model_id": "google/efficientnet-b0",
      "s3_key": "model-service-integration-test/<uuid>/image_0"
    }
  }'
```

A successful response looks like:

```json
{
  "model_specific_inference_response": {
    "model_id": "google/efficientnet-b0",
    "predicted_label": "goldfish, Carassius auratus",
    "confidence": 0.84
  }
}
```

The handler waits up to 300 seconds. The first call is slower because it downloads and loads the weights. Later calls use the in-process cache until the worker restarts.

## Tests

Unit tests do not need Postgres, Redis, or AWS. CI runs this command:

```bash
uv run --project model_service python -m pytest model_service/test -q
```

Integration tests call the running API, upload a local image to S3, and read the saved rows. They are not part of CI. Start the API and the worker first, then:

```bash
make model-service-integration
```

The EfficientNet test uploads `model_service/integration_test/fixtures/efficientnet/goldfish.jpg` to `s3://<S3_BUCKET_NAME>/model-service-integration-test/<uuid>/image_0` and expects the label `goldfish, Carassius auratus`. It then checks that `inference_request` is `succeed` and that `inference_response` stores the same prediction with `has_failure` false.

Adding a model and its integration test is described in [CONTRIBUTE.md](CONTRIBUTE.md).
