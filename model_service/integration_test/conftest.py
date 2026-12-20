import httpx
import pytest

from model_service.integration_test.harness import (
    INFERENCE_TIMEOUT_SECONDS,
    InferenceIntegration,
)
from model_service.src.global_config import GlobalConfig
from model_service.src.service.postgres.postgres_client import PostgresClient


@pytest.fixture(scope='session')
def inference() -> InferenceIntegration:
    """Client for local happy-path tests. Requires the API, worker, and database."""
    config = GlobalConfig()
    base_url = f'http://127.0.0.1:{config.http_server_port}'
    try:
        health = httpx.get(f'{base_url}/health', timeout=5)
    except httpx.ConnectError as exc:
        pytest.fail(
            'Inference API is not running. Start `make model-service` and '
            f'`make model-service-worker`. {exc}'
        )
    assert health.status_code == 200, health.text

    http = httpx.Client(base_url=base_url, timeout=INFERENCE_TIMEOUT_SECONDS)
    postgres = PostgresClient(config.postgres_database_url)
    try:
        yield InferenceIntegration(http=http, postgres=postgres, config=config)
    finally:
        http.close()
        postgres.dispose()
