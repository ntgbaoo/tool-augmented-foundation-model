from pathlib import Path
from unittest.mock import MagicMock

import pytest

from chatbot.src.service.postgres.schema_builder import SchemaBuilder


def test_register_rejects_missing_file(tmp_path: Path) -> None:
    builder = SchemaBuilder(MagicMock())

    with pytest.raises(FileNotFoundError):
        builder.register(tmp_path / 'missing.sql')


def test_register_rejects_non_sql_file(tmp_path: Path) -> None:
    file_path = tmp_path / 'schema.txt'
    file_path.write_text('not sql', encoding='utf-8')
    builder = SchemaBuilder(MagicMock())

    with pytest.raises(ValueError, match='Expected a .sql file'):
        builder.register(file_path)


def test_build_executes_registered_sql_files(tmp_path: Path) -> None:
    sql_file = tmp_path / 'prompt_request.sql'
    sql_file.write_text(
        'CREATE TABLE IF NOT EXISTS prompt_request (id INT);',
        encoding='utf-8',
    )
    postgres_client = MagicMock()
    builder = SchemaBuilder(postgres_client)
    builder.register(sql_file)

    builder.build()

    postgres_client.execute.assert_called_once_with(
        'CREATE TABLE IF NOT EXISTS prompt_request (id INT);',
    )


def test_build_skips_execute_when_no_files_registered() -> None:
    postgres_client = MagicMock()
    builder = SchemaBuilder(postgres_client)

    builder.build()

    postgres_client.execute.assert_not_called()
