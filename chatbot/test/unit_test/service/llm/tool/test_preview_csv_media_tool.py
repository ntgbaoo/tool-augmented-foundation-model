import json
from unittest.mock import MagicMock

import pytest
from langchain_core.tools import ToolException
from langgraph.types import Command

from chatbot.src.dto.request.media import CsvMedia, ImageMedia
from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from chatbot.src.service.llm.tool.definitions.base import ToolExecutionRuntime
from chatbot.src.service.llm.tool.definitions.preview_csv_media import (
    PreviewCSVMediaOutput,
    PreviewCSVMediaTool,
)
from chatbot.src.service.llm.tool.runtime import ToolRuntimeContext
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)
from chatbot.test.unit_test.service.llm.tool.constants import TOOL_REASON

CSV_BYTES = b'name,value\n' + b'a,1\n' + b'b,2\n' + b'c,3\n'


def _runtime(
    media_repository: RuntimeMediaRepository | None = None,
    tool_call_id: str = 'call_1',
) -> ToolExecutionRuntime:
    runtime = MagicMock(spec=ToolExecutionRuntime)
    runtime.context = ToolRuntimeContext(
        media_repository=media_repository or RuntimeMediaRepository(),
        graph_repository=RuntimeGraphRepository(),
        prompt_request_id='prompt-req-1',
    )
    runtime.tool_call_id = tool_call_id
    return runtime


def test_execute_returns_first_page_with_pagination_flags() -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        CsvMedia(content_type='text/csv', data=CSV_BYTES),
    )
    tool = PreviewCSVMediaTool(page_rows_cap=2)
    runtime = _runtime(media_repository)

    result = tool.execute(runtime, reason=TOOL_REASON, media_id='csv_0', page=1)

    assert isinstance(result, Command)
    assert result.update is not None
    message = result.update['messages'][0]
    payload = json.loads(message.content)
    assert payload['has_next_page'] is True
    assert payload['has_previous_page'] is False
    assert '| name | value |' in payload['csv']
    assert '| a | 1 |' in payload['csv']
    assert '| b | 2 |' in payload['csv']
    assert '| c | 3 |' not in payload['csv']
    assert isinstance(message.artifact, PreviewCSVMediaOutput)


def test_execute_returns_empty_slice_when_page_past_end() -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        CsvMedia(content_type='text/csv', data=CSV_BYTES),
    )
    tool = PreviewCSVMediaTool(page_rows_cap=2)
    runtime = _runtime(media_repository)

    result = tool.execute(runtime, reason=TOOL_REASON, media_id='csv_0', page=10)

    payload = json.loads(result.update['messages'][0].content)
    assert payload['has_next_page'] is False
    assert payload['has_previous_page'] is True
    assert payload['csv'] == '| name | value |\n| --- | --- |'


def test_execute_raises_when_media_id_missing() -> None:
    tool = PreviewCSVMediaTool()
    runtime = _runtime()

    with pytest.raises(ToolException, match='not found in media repository'):
        tool.execute(runtime, reason=TOOL_REASON, media_id='csv_0', page=1)


def test_execute_raises_when_media_is_not_csv() -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=b'png'),
    )
    tool = PreviewCSVMediaTool()
    runtime = _runtime(media_repository)

    with pytest.raises(ToolException, match='is not a CSV'):
        tool.execute(runtime, reason=TOOL_REASON, media_id='image_0', page=1)
