from unittest.mock import MagicMock

import pytest
from langchain.agents.middleware import ModelRequest
from pydantic import ValidationError
from server.src.service.llm.prompt_templates.system_prompt import (
    SYSTEM_PROMPT,
    multimodal_prompt,
)
from server.src.service.llm.tool.runtime import ToolRuntimeContext
from server.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)


def _invoke_multimodal_prompt(media_ids: list[str]) -> str:
    captured: dict[str, str] = {}

    def handler(request: ModelRequest) -> MagicMock:
        captured['system_prompt'] = request.system_prompt or ''
        return MagicMock()

    request = ModelRequest(
        model=MagicMock(),
        messages=[],
        state={'media_ids': media_ids},
    )
    multimodal_prompt.wrap_model_call(request, handler)
    return captured['system_prompt']


def test_multimodal_prompt_includes_media_ids() -> None:
    prompt = _invoke_multimodal_prompt(['image_0', 'csv_1'])

    assert SYSTEM_PROMPT in prompt
    assert '- image_0' in prompt
    assert '- csv_1' in prompt
    assert '<available_media>' in prompt
    assert '<media_usage>' in prompt
    assert 'publish_media_for_display' in prompt
    assert '[descriptive label](https://published-url.example)' in prompt


def test_multimodal_prompt_shows_none_when_no_media() -> None:
    prompt = _invoke_multimodal_prompt([])

    assert '- None' in prompt


def test_tool_runtime_context_is_frozen() -> None:
    context = ToolRuntimeContext(
        media_repository=RuntimeMediaRepository(),
        prompt_request_id='prompt-req-1',
    )

    with pytest.raises(ValidationError, match='frozen'):
        context.media_repository = RuntimeMediaRepository()
