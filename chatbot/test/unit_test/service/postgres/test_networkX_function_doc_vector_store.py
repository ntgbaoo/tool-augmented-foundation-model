from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from pgvector import Vector

from chatbot.src.exception.postgres_exception import PostgresException
from chatbot.src.model.document_embedding_model import (
    NetworkXFunctionDocEmbeddedDocument,
    NetworkXFunctionDocModel,
)
from chatbot.src.service.postgres.networkX_function_doc_vector_store import (
    NetworkXFunctionDocVectorStorePostgres,
)


def _sample_row(function_name: str = 'pagerank') -> dict:
    return {
        'document_embedding_id': str(uuid4()),
        'function_name': function_name,
        'document': 'Compute PageRank for G.',
        'embedding': [0.1, 0.2, 0.3],
        'created_at': datetime.now(timezone.utc),
    }


@pytest.fixture
def postgres_client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def repository(
    postgres_client: MagicMock,
) -> NetworkXFunctionDocVectorStorePostgres:
    return NetworkXFunctionDocVectorStorePostgres(postgres_client)


def test_upsert_returns_models(
    repository: NetworkXFunctionDocVectorStorePostgres,
    postgres_client: MagicMock,
) -> None:
    row = _sample_row()
    postgres_client.executemany_and_fetch_all.return_value = [row]
    doc = NetworkXFunctionDocEmbeddedDocument(
        function_name='pagerank',
        document='Compute PageRank for G.',
        embedding=[0.1, 0.2, 0.3],
    )

    models = repository.upsert([doc])

    assert len(models) == 1
    assert isinstance(models[0], NetworkXFunctionDocModel)
    assert models[0].function_name == 'pagerank'
    assert models[0].document == 'Compute PageRank for G.'
    sql, params_list = postgres_client.executemany_and_fetch_all.call_args.args
    assert 'networkX_function_doc_vector_store' in sql
    assert 'ON CONFLICT (function_name)' in sql
    assert 'EXCLUDED.function_document' in sql
    assert params_list[0]['function_name'] == 'pagerank'
    assert params_list[0]['function_document'] == 'Compute PageRank for G.'
    assert params_list[0]['embedding'] == Vector([0.1, 0.2, 0.3])


def test_upsert_returns_empty_list_when_no_documents(
    repository: NetworkXFunctionDocVectorStorePostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.executemany_and_fetch_all.return_value = []

    models = repository.upsert([])

    assert models == []
    postgres_client.executemany_and_fetch_all.assert_called_once()
    _, params_list = postgres_client.executemany_and_fetch_all.call_args.args
    assert params_list == []


def test_search_returns_models(
    repository: NetworkXFunctionDocVectorStorePostgres,
    postgres_client: MagicMock,
) -> None:
    row = _sample_row('betweenness_centrality')
    postgres_client.execute_and_fetch_all.return_value = [row]
    query = [0.5, 0.5, 0.0]

    models = repository.search(query, top_k=3)

    assert len(models) == 1
    assert models[0].function_name == 'betweenness_centrality'
    sql, params = postgres_client.execute_and_fetch_all.call_args.args
    assert 'networkX_function_doc_vector_store' in sql
    assert '<=>' in sql
    assert 'function_document AS document' in sql
    assert params['query_embedding'] == Vector(query)
    assert params['top_k'] == 3


def test_search_uses_default_top_k(
    repository: NetworkXFunctionDocVectorStorePostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.execute_and_fetch_all.return_value = []

    repository.search([0.1, 0.2])

    _, params = postgres_client.execute_and_fetch_all.call_args.args
    assert params['top_k'] == 5


def test_count_reads_row_count_alias(
    repository: NetworkXFunctionDocVectorStorePostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.execute_and_fetch_one.return_value = {'row_count': 7}

    assert repository.count() == 7
    sql = postgres_client.execute_and_fetch_one.call_args.args[0]
    assert 'COUNT(*) AS row_count' in sql
    assert 'networkX_function_doc_vector_store' in sql


def test_count_raises_when_fetch_returns_none(
    repository: NetworkXFunctionDocVectorStorePostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.execute_and_fetch_one.return_value = None

    with pytest.raises(PostgresException):
        repository.count()


def test_truncate_executes_truncate_sql(
    repository: NetworkXFunctionDocVectorStorePostgres,
    postgres_client: MagicMock,
) -> None:
    repository.truncate()

    sql = postgres_client.execute.call_args.args[0]
    assert 'TRUNCATE TABLE' in sql
    assert 'networkX_function_doc_vector_store' in sql
