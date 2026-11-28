from pathlib import Path

from chatbot.src.service.postgres.postgres_client import PostgresClient
from chatbot.src.service.postgres.schema_builder import SchemaBuilder

_SCHEMA_DIR = Path(__file__).resolve().parent / 'schema'
_SCHEMA_FILES = (
    'vector_extension.sql',
    'prompt_request.sql',
    'prompt_event.sql',
    'prompt_response.sql',
    'request_media.sql',
    'networkX_function_doc_vector_store.sql',
)


def schema_and_migrate_db(postgres_client: PostgresClient) -> None:
    builder = SchemaBuilder(postgres_client)
    for filename in _SCHEMA_FILES:
        builder.register(str(_SCHEMA_DIR / filename))
    builder.build()
