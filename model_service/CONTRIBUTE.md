# Contributing to model service

Setup and day-to-day commands are in [README.md](README.md). This file covers adding a model and its local integration test.

Run the API and the worker in separate terminals before any manual call or integration test:

```bash
make model-service
make model-service-worker
```

## Add a model

1. Add a class under `model_service/src/service/model/model_definition/`.
1. Decorate it with `@register_model` and implement `get_model_id`.
1. Provide a request model and a response model. The request `model_id` must be a literal of that same id.
1. Import the class from `model_service/src/service/model/model_definition/__init__.py` so registration runs at startup.
1. If the model reads an object from S3, take that key on the request model. The worker downloads it with the service `S3Client`.

`google/efficientnet-b0` in `EfficientNet.py` is the pattern to copy. The registry builds the `POST /inference` body from every registered request model. The outer `model_id` has to match the nested one.

After the worker restarts, its log must list the inference task. A new model does not add a Celery task. The existing `process_inference_request` task dispatches on `model_id`.

## Add an integration test

Add one happy-path test per model under `model_service/integration_test/`. Do not put it in `model_service/test/`. CI runs that directory only, and `testpaths` ignores `integration_test`.

For a model that needs an S3 object, commit a small fixture and pass it as `local_artifact`. The harness uploads the file to `model-service-integration-test/{uuid}/image_0` in `S3_BUCKET_NAME`, calls `POST /inference` with `origin` set to `integration_test`, and checks `inference_request` and `inference_response`.

```python
from pathlib import Path

from model_service.integration_test.harness import InferenceIntegration

FIXTURE = Path(__file__).parent / 'fixtures' / 'your_model' / 'sample.jpg'
MODEL_ID = 'your/model-id'


def test_your_model_happy_path(inference: InferenceIntegration) -> None:
    prediction = inference.run_happy_path(
        model_id=MODEL_ID,
        local_artifact=FIXTURE,
    )

    assert prediction['predicted_label'] == 'expected label'
```

Omit `local_artifact` when the model does not read S3. Pass extra request fields with `request_body`. Assert only the prediction that proves the model ran. Persistence is already checked inside `run_happy_path`.

Run the new test with the API and worker already up:

```bash
make model-service-integration
```

The call uses the AWS keys, bucket, and database in `model_service/.env`. The first run for a new model can take a few minutes while weights download.

## Unit tests and checks

Unit tests mock S3, Postgres, and Celery. Add them under `model_service/test/unit_test/` for request validation, the new model class, and failure handling.

```bash
uv run --project model_service python -m pytest model_service/test -q
uv run --project model_service mypy --config-file model_service/pyproject.toml model_service/src
uvx ruff@0.16.3 check --config model_service/pyproject.toml model_service
uvx ruff@0.16.3 format --check --config model_service/pyproject.toml model_service
```

Pre-commit runs Ruff and mypy for `model_service/`. It does not run these unit tests or the integration tests.
