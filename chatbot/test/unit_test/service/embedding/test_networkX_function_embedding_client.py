import asyncio
from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from langchain_core.embeddings import Embeddings

from chatbot.src.model.document_embedding_model import NetworkXFunctionDocModel
from chatbot.src.service.embedding.networkX_function_embedding_client import (
    NetworkXFunctionsEmbeddingAPIClient,
)


class _StubEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2]


def _persisted(function_name: str) -> NetworkXFunctionDocModel:
    return NetworkXFunctionDocModel(
        document_embedding_id=str(uuid4()),
        function_name=function_name,
        document=f'doc {function_name}',
        embedding=[0.1, 0.2],
        created_at=datetime.now(timezone.utc),
    )


def _client(
    vector_store: MagicMock,
    api_client: MagicMock,
    embedder: Embeddings | None = None,
) -> NetworkXFunctionsEmbeddingAPIClient:
    return NetworkXFunctionsEmbeddingAPIClient(
        networkX_api_client=api_client,
        networkX_function_doc_vector_store=vector_store,
        embedder=embedder or _StubEmbeddings(),
    )


def test_need_to_reset_embedding_when_store_is_smaller_than_allowlist() -> None:
    vector_store = MagicMock()
    vector_store.count.return_value = 1
    api_client = MagicMock()
    api_client.support_networkX_functions = ['pagerank', 'hits']

    assert _client(vector_store, api_client).need_to_reset_embedding() is True


def test_need_to_reset_embedding_false_when_counts_match() -> None:
    vector_store = MagicMock()
    vector_store.count.return_value = 2
    api_client = MagicMock()
    api_client.support_networkX_functions = ['pagerank', 'hits']

    assert _client(vector_store, api_client).need_to_reset_embedding() is False


def test_reset_embedding_truncates_then_upserts() -> None:
    vector_store = MagicMock()
    persisted = [_persisted('pagerank')]
    vector_store.upsert.return_value = persisted
    api_client = MagicMock()
    api_client.support_networkX_functions = ['pagerank']
    api_client.get_networkX_function_code_doc.return_value = 'pagerank doc'

    result = asyncio.run(_client(vector_store, api_client).reset_embedding())

    assert result == persisted
    vector_store.truncate.assert_called_once_with()
    upserted = vector_store.upsert.call_args.args[0]
    assert len(upserted) == 1
    assert upserted[0].function_name == 'pagerank'
    assert upserted[0].document == 'pagerank doc'
    assert upserted[0].embedding == [0.1, 0.2]


def test_reset_embedding_raises_when_one_doc_fails() -> None:
    vector_store = MagicMock()
    api_client = MagicMock()
    api_client.support_networkX_functions = ['pagerank']
    api_client.get_networkX_function_code_doc.return_value = 'pagerank doc'
    embedder = MagicMock(spec=Embeddings)
    embedder.embed_query.side_effect = RuntimeError('quota')

    with pytest.raises(RuntimeError, match='Embedding failed for NetworkX function'):
        asyncio.run(_client(vector_store, api_client, embedder).reset_embedding())

    vector_store.truncate.assert_not_called()
    vector_store.upsert.assert_not_called()
