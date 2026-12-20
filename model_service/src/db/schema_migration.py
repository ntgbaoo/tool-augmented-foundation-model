import logging
from pathlib import Path

from model_service.src.global_config import GlobalConfig
from model_service.src.service.postgres.postgres_client import PostgresClient

_SCHEMA_DIR = Path(__file__).resolve().parent / 'schema'
_SCHEMA_FILES = (
    'inference_request.sql',
    'inference_response.sql',
)


def schema_and_migrate_db(postgres_client: PostgresClient) -> None:
    """Create the inference tables when they do not already exist."""
    for filename in _SCHEMA_FILES:
        sql = (_SCHEMA_DIR / filename).read_text(encoding='utf-8')
        logging.info('Schema migration: applying %s', filename)
        postgres_client.execute(sql)


def ensure_schema() -> None:
    """Open a Postgres client, apply the schema, and dispose the client."""
    postgres_client = PostgresClient(GlobalConfig().postgres_database_url)
    try:
        schema_and_migrate_db(postgres_client)
    finally:
        postgres_client.dispose()
