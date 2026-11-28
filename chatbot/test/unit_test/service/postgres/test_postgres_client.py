from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import psycopg
import pytest
from pgvector import Vector

from chatbot.src.service.postgres.postgres_client import (
    PostgresClient,
    _register_pgvector,
)


@pytest.fixture(autouse=True)
def _noop_sqlalchemy_connect_listener(request: pytest.FixtureRequest):
    r"""PostgresClient registers pgvector on engine connect; MagicMock engines cannot."""
    if request.node.name == 'test_init_registers_pgvector_on_connect':
        yield
        return
    with patch(
        'chatbot.src.service.postgres.postgres_client.event.listens_for',
        return_value=lambda listener: listener,
    ):
        yield


class FakeRowMapping:
    def items(self):
        return [
            ('prompt_request_id', uuid4()),
            ('prompt', 'hello'),
            ('count', 1),
        ]


class FakeRow:
    _mapping = FakeRowMapping()


def _mock_engine() -> MagicMock:
    mock_conn = MagicMock()
    mock_engine = MagicMock()
    mock_engine.begin.return_value.__enter__.return_value = mock_conn
    mock_engine.connect.return_value.__enter__.return_value = mock_conn
    return mock_engine, mock_conn


@patch('chatbot.src.service.postgres.postgres_client.create_engine')
def test_normalize_row_converts_uuid_values_to_strings(
    mock_create_engine: MagicMock,
) -> None:
    mock_create_engine.return_value = _mock_engine()[0]

    normalized = PostgresClient._normalize_row(FakeRow())

    assert isinstance(normalized['prompt_request_id'], str)
    assert normalized['prompt'] == 'hello'
    assert normalized['count'] == 1


def test_normalize_row_converts_pgvector_to_float_list() -> None:
    row_id = uuid4()
    row = SimpleNamespace(
        _mapping={
            'document_embedding_id': row_id,
            'embedding': Vector([0.5, 1.0, -2.0]),
        }
    )

    normalized = PostgresClient._normalize_row(row)

    assert normalized['document_embedding_id'] == str(row_id)
    assert normalized['embedding'] == [0.5, 1.0, -2.0]
    assert isinstance(normalized['embedding'], list)


@patch('chatbot.src.service.postgres.postgres_client.create_engine')
def test_execute_returns_rowcount(mock_create_engine: MagicMock) -> None:
    mock_engine, mock_conn = _mock_engine()
    mock_result = MagicMock()
    mock_result.rowcount = 2
    mock_conn.execute.return_value = mock_result
    mock_create_engine.return_value = mock_engine

    client = PostgresClient('postgresql+psycopg://u:p@localhost/db')

    assert (
        client.execute('UPDATE prompt_request SET status = :status', {'status': 'done'})
        == 2
    )


@patch('chatbot.src.service.postgres.postgres_client.create_engine')
def test_execute_and_fetch_one_returns_normalized_row(
    mock_create_engine: MagicMock,
) -> None:
    mock_engine, mock_conn = _mock_engine()
    mock_result = MagicMock()
    mock_result.first.return_value = FakeRow()
    mock_conn.execute.return_value = mock_result
    mock_create_engine.return_value = mock_engine

    client = PostgresClient('postgresql+psycopg://u:p@localhost/db')
    row = client.execute_and_fetch_one('SELECT 1')

    assert row is not None
    assert isinstance(row['prompt_request_id'], str)


@patch('chatbot.src.service.postgres.postgres_client.create_engine')
def test_execute_and_fetch_one_returns_none_when_no_row(
    mock_create_engine: MagicMock,
) -> None:
    mock_engine, mock_conn = _mock_engine()
    mock_result = MagicMock()
    mock_result.first.return_value = None
    mock_conn.execute.return_value = mock_result
    mock_create_engine.return_value = mock_engine

    client = PostgresClient('postgresql+psycopg://u:p@localhost/db')

    assert client.execute_and_fetch_one('SELECT 1') is None


@patch('chatbot.src.service.postgres.postgres_client.create_engine')
def test_execute_and_fetch_all_returns_normalized_rows(
    mock_create_engine: MagicMock,
) -> None:
    mock_engine, mock_conn = _mock_engine()
    mock_result = MagicMock()
    mock_result.fetchall.return_value = [FakeRow(), FakeRow()]
    mock_conn.execute.return_value = mock_result
    mock_create_engine.return_value = mock_engine

    client = PostgresClient('postgresql+psycopg://u:p@localhost/db')
    rows = client.execute_and_fetch_all('SELECT 1')

    assert len(rows) == 2
    assert isinstance(rows[0]['prompt_request_id'], str)


@patch('chatbot.src.service.postgres.postgres_client.create_engine')
def test_executemany_runs_batch(mock_create_engine: MagicMock) -> None:
    mock_engine, mock_conn = _mock_engine()
    mock_create_engine.return_value = mock_engine

    client = PostgresClient('postgresql+psycopg://u:p@localhost/db')
    client.executemany(
        'INSERT INTO prompt_request (prompt) VALUES (:prompt)',
        [{'prompt': 'a'}, {'prompt': 'b'}],
    )

    mock_conn.execute.assert_called_once()


@patch('chatbot.src.service.postgres.postgres_client.create_engine')
def test_executemany_and_fetch_all_returns_normalized_rows(
    mock_create_engine: MagicMock,
) -> None:
    mock_engine, mock_conn = _mock_engine()
    mock_result = MagicMock()
    mock_result.first.side_effect = [FakeRow(), FakeRow()]
    mock_conn.execute.return_value = mock_result
    mock_create_engine.return_value = mock_engine

    client = PostgresClient('postgresql+psycopg://u:p@localhost/db')
    rows = client.executemany_and_fetch_all(
        'INSERT INTO prompt_request (prompt) VALUES (:prompt) RETURNING prompt_request_id',
        [{'prompt': 'a'}, {'prompt': 'b'}],
    )

    assert len(rows) == 2
    assert isinstance(rows[0]['prompt_request_id'], str)
    assert mock_conn.execute.call_count == 2


@patch('chatbot.src.service.postgres.postgres_client.create_engine')
def test_executemany_and_fetch_all_raises_when_row_missing(
    mock_create_engine: MagicMock,
) -> None:
    from chatbot.src.exception.postgres_exception import PostgresException

    mock_engine, mock_conn = _mock_engine()
    mock_result = MagicMock()
    mock_result.first.return_value = None
    mock_conn.execute.return_value = mock_result
    mock_create_engine.return_value = mock_engine

    client = PostgresClient('postgresql+psycopg://u:p@localhost/db')

    with pytest.raises(PostgresException, match='No row returned for query'):
        client.executemany_and_fetch_all(
            'INSERT INTO prompt_request (prompt) VALUES (:prompt) RETURNING prompt_request_id',
            [{'prompt': 'a'}],
        )


@patch('chatbot.src.service.postgres.postgres_client.create_engine')
def test_execute_and_fetch_one_on_returns_normalized_row(
    mock_create_engine: MagicMock,
) -> None:
    mock_engine, mock_conn = _mock_engine()
    mock_result = MagicMock()
    mock_result.first.return_value = FakeRow()
    mock_conn.execute.return_value = mock_result
    mock_create_engine.return_value = mock_engine

    client = PostgresClient('postgresql+psycopg://u:p@localhost/db')
    row = client.execute_and_fetch_one_on(mock_conn, 'SELECT 1')

    assert row is not None
    assert isinstance(row['prompt_request_id'], str)


@patch('chatbot.src.service.postgres.postgres_client.create_engine')
def test_executemany_and_fetch_all_on_returns_normalized_rows(
    mock_create_engine: MagicMock,
) -> None:
    mock_engine, mock_conn = _mock_engine()
    mock_result = MagicMock()
    mock_result.first.side_effect = [FakeRow(), FakeRow()]
    mock_conn.execute.return_value = mock_result
    mock_create_engine.return_value = mock_engine

    client = PostgresClient('postgresql+psycopg://u:p@localhost/db')
    rows = client.executemany_and_fetch_all_on(
        mock_conn,
        'INSERT INTO request_media (prompt_request_id) VALUES (:prompt_request_id) RETURNING prompt_request_id',
        [{'prompt_request_id': 'a'}, {'prompt_request_id': 'b'}],
    )

    assert len(rows) == 2
    assert mock_conn.execute.call_count == 2


@patch('chatbot.src.service.postgres.postgres_client.register_vector')
@patch('chatbot.src.service.postgres.postgres_client.event.listens_for')
@patch('chatbot.src.service.postgres.postgres_client.create_engine')
def test_init_registers_pgvector_on_connect(
    mock_create_engine: MagicMock,
    mock_listens_for: MagicMock,
    mock_register_vector: MagicMock,
) -> None:
    mock_engine, _ = _mock_engine()
    mock_create_engine.return_value = mock_engine
    connect_listener = MagicMock()
    mock_listens_for.return_value = connect_listener

    PostgresClient('postgresql+psycopg://u:p@localhost/db')

    mock_listens_for.assert_called_once_with(mock_engine, 'connect')
    connect_listener.assert_called_once()
    listener = connect_listener.call_args.args[0]
    dbapi_connection = MagicMock()
    listener(dbapi_connection, None)
    mock_register_vector.assert_called_once_with(dbapi_connection)


@patch('chatbot.src.service.postgres.postgres_client.register_vector')
def test_register_pgvector_creates_extension_when_type_missing(
    mock_register_vector: MagicMock,
) -> None:
    connection = MagicMock()
    connection.autocommit = False
    cursor = MagicMock()
    connection.cursor.return_value.__enter__.return_value = cursor
    mock_register_vector.side_effect = [
        psycopg.ProgrammingError('vector type not found in the database'),
        None,
    ]

    _register_pgvector(connection, None)

    cursor.execute.assert_called_once_with('CREATE EXTENSION IF NOT EXISTS vector')
    assert mock_register_vector.call_count == 2
    assert connection.autocommit is False


@patch('chatbot.src.service.postgres.postgres_client.register_vector')
def test_register_pgvector_reraises_unrelated_programming_error(
    mock_register_vector: MagicMock,
) -> None:
    connection = MagicMock()
    connection.autocommit = False
    mock_register_vector.side_effect = psycopg.ProgrammingError('syntax error')

    with pytest.raises(psycopg.ProgrammingError, match='syntax error'):
        _register_pgvector(connection, None)

    connection.cursor.assert_not_called()


@patch('chatbot.src.service.postgres.postgres_client.create_engine')
def test_dispose_closes_engine(mock_create_engine: MagicMock) -> None:
    mock_engine, _ = _mock_engine()
    mock_create_engine.return_value = mock_engine

    client = PostgresClient('postgresql+psycopg://u:p@localhost/db')
    client.dispose()

    mock_engine.dispose.assert_called_once_with()
