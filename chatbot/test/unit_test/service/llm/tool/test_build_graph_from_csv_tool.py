from unittest.mock import MagicMock

import pytest
from langchain_core.tools import ToolException
from langgraph.types import Command

from chatbot.src.dto.request.media import CsvMedia, ImageMedia
from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from chatbot.src.service.llm.tool.definitions.base import ToolExecutionRuntime
from chatbot.src.service.llm.tool.definitions.build_graph_from_csv import (
    BuildGraphFromCSVOutput,
    BuildGraphFromCSVTool,
)
from chatbot.src.service.llm.tool.runtime import ToolRuntimeContext
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)
from chatbot.test.unit_test.service.llm.tool.constants import TOOL_REASON

CSV_BYTES = b'source,target,relation\nAlice,Bob,knows\nBob,Carol,knows\n'


def _runtime(
    media_repository: RuntimeMediaRepository | None = None,
    graph_repository: RuntimeGraphRepository | None = None,
    tool_call_id: str = 'call_1',
) -> ToolExecutionRuntime:
    runtime = MagicMock(spec=ToolExecutionRuntime)
    runtime.context = ToolRuntimeContext(
        media_repository=media_repository or RuntimeMediaRepository(),
        graph_repository=graph_repository or RuntimeGraphRepository(),
        prompt_request_id='prompt-req-1',
    )
    runtime.tool_call_id = tool_call_id
    return runtime


def test_execute_builds_graph_and_returns_graph_id() -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        CsvMedia(content_type='text/csv', data=CSV_BYTES),
    )
    graph_repository = RuntimeGraphRepository()
    tool = BuildGraphFromCSVTool()
    runtime = _runtime(media_repository, graph_repository)

    result = tool.execute(
        runtime,
        reason=TOOL_REASON,
        media_id='csv_0',
        source_node_column_name='source',
        destination_node_column_name='target',
        relation_column_name='relation',
    )

    assert isinstance(result, Command)
    assert result.update is not None
    assert result.update['graph_ids'] == ['graph_0']
    stored = graph_repository.get('graph_0')
    assert stored is not None
    assert stored.node_idx_map[0] == 'Alice'
    message = result.update['messages'][0]
    assert message.tool_call_id == 'call_1'
    assert isinstance(message.artifact, BuildGraphFromCSVOutput)
    assert message.artifact.new_graph_id == 'graph_0'
    assert 'graph_0' in message.content


def test_execute_raises_when_media_id_missing() -> None:
    tool = BuildGraphFromCSVTool()
    runtime = _runtime()

    with pytest.raises(ToolException, match='not found in media repository'):
        tool.execute(
            runtime,
            reason=TOOL_REASON,
            media_id='csv_0',
            source_node_column_name='source',
            destination_node_column_name='target',
            relation_column_name='relation',
        )


def test_execute_raises_when_media_is_not_csv() -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=b'png'),
    )
    tool = BuildGraphFromCSVTool()
    runtime = _runtime(media_repository)

    with pytest.raises(ToolException, match='is not a CSV'):
        tool.execute(
            runtime,
            reason=TOOL_REASON,
            media_id='image_0',
            source_node_column_name='source',
            destination_node_column_name='target',
            relation_column_name='relation',
        )


def test_execute_raises_when_column_names_invalid() -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        CsvMedia(content_type='text/csv', data=CSV_BYTES),
    )
    tool = BuildGraphFromCSVTool()
    runtime = _runtime(media_repository)

    with pytest.raises(ToolException, match='missing_col'):
        tool.execute(
            runtime,
            reason=TOOL_REASON,
            media_id='csv_0',
            source_node_column_name='missing_col',
            destination_node_column_name='target',
            relation_column_name='relation',
        )
