from uuid import uuid4

import pytest

from chatbot.src.dto.request.prompt_streaming_request import PromptStreamingRequest


def test_prompt_streaming_request_accepts_valid_uuid() -> None:
    prompt_request_id = str(uuid4())

    dto = PromptStreamingRequest(prompt_request_id=prompt_request_id)

    assert dto.prompt_request_id == prompt_request_id


def test_prompt_streaming_request_rejects_invalid_uuid() -> None:
    with pytest.raises(ValueError, match='not a valid UUID'):
        PromptStreamingRequest(prompt_request_id='not-a-uuid')
