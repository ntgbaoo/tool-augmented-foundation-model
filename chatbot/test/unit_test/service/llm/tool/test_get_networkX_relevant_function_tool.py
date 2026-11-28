import json
from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

from langchain_core.embeddings import Embeddings
from langgraph.types import Command

from chatbot.src.model.document_embedding_model import NetworkXFunctionDocModel
from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from chatbot.src.service.llm.tool.definitions.base import ToolExecutionRuntime
from chatbot.src.service.llm.tool.definitions.get_networkX_relevant_function import (
    GetNetworkXRelevantFunctionTool,
    GetNetworkXRelevantFunctionToolOutput,
)
from chatbot.src.service.llm.tool.runtime import ToolRuntimeContext
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)
from chatbot.src.service.postgres.networkX_function_doc_vector_store import (
    NetworkXFunctionDocVectorStorePostgres,
)
from chatbot.test.unit_test.service.llm.tool.constants import TOOL_REASON


class _StubEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.25, 0.5, 0.75]


def _match(function_name: str) -> NetworkXFunctionDocModel:
    return NetworkXFunctionDocModel(
        document_embedding_id=str(uuid4()),
        function_name=function_name,
        document=f'doc for {function_name}',
        embedding=[0.1, 0.2],
        created_at=datetime.now(timezone.utc),
    )


def _runtime(tool_call_id: str = 'call_1') -> ToolExecutionRuntime:
    runtime = MagicMock(spec=ToolExecutionRuntime)
    runtime.context = ToolRuntimeContext(
        media_repository=RuntimeMediaRepository(),
        graph_repository=RuntimeGraphRepository(),
        prompt_request_id='prompt-req-1',
    )
    runtime.tool_call_id = tool_call_id
    return runtime


def _vector_store(
    matches: list[NetworkXFunctionDocModel],
) -> NetworkXFunctionDocVectorStorePostgres:
    store = NetworkXFunctionDocVectorStorePostgres(MagicMock())
    store.search = MagicMock(return_value=matches)
    return store


def test_execute_returns_matched_function_names() -> None:
    vector_store = _vector_store([_match('pagerank'), _match('hits')])
    tool = GetNetworkXRelevantFunctionTool(
        networkX_function_doc_vector_store=vector_store,
        embedding_model=_StubEmbeddings(),
    )

    result = tool.execute(
        _runtime(),
        reason=TOOL_REASON,
        intent='rank nodes by importance',
    )

    assert isinstance(result, Command)
    message = result.update['messages'][0]
    payload = json.loads(message.content)
    assert [item['function_name'] for item in payload['functions']] == [
        'pagerank',
        'hits',
    ]
    assert payload['functions'][0]['document'] == 'doc for pagerank'
    assert isinstance(message.artifact, GetNetworkXRelevantFunctionToolOutput)
    vector_store.search.assert_called_once_with([0.25, 0.5, 0.75], 3)


def test_execute_returns_empty_functions_when_store_is_empty() -> None:
    vector_store = _vector_store([])
    tool = GetNetworkXRelevantFunctionTool(
        networkX_function_doc_vector_store=vector_store,
        embedding_model=_StubEmbeddings(),
    )

    result = tool.execute(
        _runtime(),
        reason=TOOL_REASON,
        intent='something unsupported',
    )

    payload = json.loads(result.update['messages'][0].content)
    assert payload['functions'] == []
