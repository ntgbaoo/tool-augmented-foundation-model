from unittest.mock import MagicMock, patch

from server.src.main import schema_and_migrate_db


@patch('server.src.main.SchemaBuilder')
def test_schema_and_migrate_db_registers_schema_files(
    mock_builder_cls: MagicMock,
) -> None:
    mock_builder = MagicMock()
    mock_builder_cls.return_value = mock_builder
    postgres_client = MagicMock()

    schema_and_migrate_db(postgres_client)

    assert mock_builder.register.call_count == 3
    mock_builder.build.assert_called_once_with()
