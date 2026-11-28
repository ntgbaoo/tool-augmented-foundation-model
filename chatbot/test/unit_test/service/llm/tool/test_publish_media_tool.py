import asyncio
from unittest.mock import MagicMock

import pytest
from langchain_core.tools import ToolException
from langgraph.types import Command

from chatbot.src.dto.request.media import ImageMedia
from chatbot.src.exception.aws_exception import S3Exception
from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from chatbot.src.service.llm.tool.definitions.base import ToolExecutionRuntime
from chatbot.src.service.llm.tool.definitions.publish_media import (
    PublishMediaForDisplayTool,
    PublishMediaForDisplayToolOutput,
)
from chatbot.src.service.llm.tool.runtime import ToolRuntimeContext
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)
from chatbot.src.service.media_artifacts.s3 import S3Client
from chatbot.test.unit_test.service.llm.tool.constants import TOOL_REASON


def _runtime(
    media_repository: RuntimeMediaRepository | None = None,
    prompt_request_id: str = 'prompt-req-1',
    tool_call_id: str = 'call_1',
) -> ToolExecutionRuntime:
    runtime = MagicMock(spec=ToolExecutionRuntime)
    runtime.context = ToolRuntimeContext(
        media_repository=media_repository or RuntimeMediaRepository(),
        graph_repository=RuntimeGraphRepository(),
        prompt_request_id=prompt_request_id,
    )
    runtime.tool_call_id = tool_call_id
    return runtime


def _publish_tool(
    s3_client: MagicMock | None = None,
    prefix: str = 'local/published_media',
) -> PublishMediaForDisplayTool:
    mock_s3 = s3_client or MagicMock(spec=S3Client)
    if s3_client is None:
        mock_s3.presigned_get_url.side_effect = lambda key: (
            f'https://example.com/{key}?sig=1'
        )
    return PublishMediaForDisplayTool(
        s3_client=mock_s3,
        published_media_s3_prefix=prefix,
    )


def test_aexecute_publishes_media_and_returns_markdown_links() -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=b'png-bytes'),
    )
    s3_client = MagicMock(spec=S3Client)
    s3_client.presigned_get_url.return_value = 'https://example.com/published?sig=1'
    tool = _publish_tool(s3_client=s3_client)
    runtime = _runtime(media_repository, prompt_request_id='req-42')

    result = asyncio.run(
        tool.aexecute(runtime, reason=TOOL_REASON, media_ids=['image_0'])
    )

    assert isinstance(result, Command)
    assert result.update is not None
    assert result.update['published_media_urls'] == [
        'https://example.com/published?sig=1'
    ]
    message = result.update['messages'][0]
    assert '[image_0](https://example.com/published?sig=1)' in message.content
    assert message.tool_call_id == 'call_1'
    artifact = message.artifact
    assert isinstance(artifact, PublishMediaForDisplayToolOutput)
    assert artifact.published_media_urls == ['https://example.com/published?sig=1']
    s3_client.upload_media_artifact.assert_called_once()
    upload_kwargs = s3_client.upload_media_artifact.call_args
    assert upload_kwargs[0][1] == 'local/published_media/req-42/image_0'
    s3_client.presigned_get_url.assert_called_once_with(
        'local/published_media/req-42/image_0',
    )


def test_aexecute_raises_when_media_ids_empty() -> None:
    tool = _publish_tool()
    runtime = _runtime()

    with pytest.raises(ToolException, match='No media_ids provided'):
        asyncio.run(tool.aexecute(runtime, reason=TOOL_REASON, media_ids=[]))


def test_aexecute_raises_when_media_not_found() -> None:
    tool = _publish_tool()
    runtime = _runtime(RuntimeMediaRepository())

    with pytest.raises(ToolException, match='missing does NOT exist'):
        asyncio.run(tool.aexecute(runtime, reason=TOOL_REASON, media_ids=['missing']))


def test_aexecute_reports_partial_failure_without_aborting_batch() -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=b'first'),
    )
    media_repository.add(
        ImageMedia(content_type='image/png', data=b'second'),
    )
    s3_client = MagicMock(spec=S3Client)

    def upload_side_effect(media: ImageMedia, key: str) -> None:
        if key.endswith('image_1'):
            raise S3Exception('upload failed')

    s3_client.upload_media_artifact.side_effect = upload_side_effect
    s3_client.presigned_get_url.return_value = 'https://example.com/ok?sig=1'
    tool = _publish_tool(s3_client=s3_client)
    runtime = _runtime(media_repository)

    result = asyncio.run(
        tool.aexecute(runtime, reason=TOOL_REASON, media_ids=['image_0', 'image_1'])
    )

    assert result.update['published_media_urls'] == ['https://example.com/ok?sig=1']
    message = result.update['messages'][0]
    assert '[image_0](https://example.com/ok?sig=1)' in message.content
    assert 'image_1: failed' in message.content


def test_execute_delegates_to_aexecute() -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=b'png-bytes'),
    )
    tool = _publish_tool()
    runtime = _runtime(media_repository)

    result = tool.execute(runtime, reason=TOOL_REASON, media_ids=['image_0'])

    assert isinstance(result, Command)
    assert result.update['published_media_urls']


def test_tool_call_schema_excludes_runtime() -> None:
    tool = _publish_tool()

    assert 'runtime' in tool.get_input_schema().model_fields
    assert 'runtime' not in tool.tool_call_schema.model_fields
    schema = tool.tool_call_schema.model_json_schema()
    assert 'media_ids' in schema['properties']
