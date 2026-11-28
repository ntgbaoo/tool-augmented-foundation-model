from uuid import uuid4

import pytest

from chatbot.src.dto.response.prompt_response import PromptResponse


def test_prompt_response_serializes_ids() -> None:
    prompt_request_id = str(uuid4())
    conversation_id = str(uuid4())

    dto = PromptResponse(
        prompt_request_id=prompt_request_id,
        conversation_id=conversation_id,
    )

    assert dto.model_dump(mode='json') == {
        'prompt_request_id': prompt_request_id,
        'conversation_id': conversation_id,
    }


def test_prompt_response_rejects_invalid_uuids() -> None:
    with pytest.raises(ValueError, match='Invalid UUID'):
        PromptResponse(
            prompt_request_id='not-a-uuid',
            conversation_id=str(uuid4()),
        )

    with pytest.raises(ValueError, match='Invalid UUID'):
        PromptResponse(
            prompt_request_id=str(uuid4()),
            conversation_id='not-a-uuid',
        )
