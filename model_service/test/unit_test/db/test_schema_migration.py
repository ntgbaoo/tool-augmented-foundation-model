from unittest.mock import MagicMock, patch

from model_service.src.db.schema_migration import ensure_schema, schema_and_migrate_db


def test_schema_and_migrate_db_applies_request_then_response() -> None:
    client = MagicMock()

    schema_and_migrate_db(client)

    executed = [call.args[0] for call in client.execute.call_args_list]
    assert 'inference_request' in executed[0]
    assert 'inference_response' in executed[1]


def test_ensure_schema_disposes_client() -> None:
    client = MagicMock()
    with patch(
        'model_service.src.db.schema_migration.PostgresClient',
        return_value=client,
    ):
        ensure_schema()

    client.execute.assert_called()
    client.dispose.assert_called_once()
