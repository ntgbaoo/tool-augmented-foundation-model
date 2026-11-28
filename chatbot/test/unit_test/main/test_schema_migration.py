from unittest.mock import MagicMock, patch

from chatbot.src.db.schema_migration import schema_and_migrate_db


@patch('chatbot.src.db.schema_migration.SchemaBuilder')
def test_schema_and_migrate_db_registers_schema_files(
    mock_builder_cls: MagicMock,
) -> None:
    mock_builder = MagicMock()
    mock_builder_cls.return_value = mock_builder
    postgres_client = MagicMock()

    schema_and_migrate_db(postgres_client)

    assert mock_builder.register.call_count == 6
    registered = [call.args[0] for call in mock_builder.register.call_args_list]
    assert registered[0].endswith('vector_extension.sql')
    assert registered[-1].endswith('networkX_function_doc_vector_store.sql')
    mock_builder.build.assert_called_once_with()
