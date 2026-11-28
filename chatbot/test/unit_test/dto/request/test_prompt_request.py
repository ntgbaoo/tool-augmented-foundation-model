from uuid import uuid4

import pytest

from chatbot.src.dto.request.prompt_request import PromptRequest


def test_prompt_request_requires_fingerprint_id() -> None:
    with pytest.raises(ValueError):
        PromptRequest(prompt='hello')


def test_prompt_request_accepts_null_conversation_id() -> None:
    dto = PromptRequest(prompt='hello', fingerprint_id='fp-1')

    assert dto.fingerprint_id == 'fp-1'
    assert dto.conversation_id is None


def test_prompt_request_rejects_invalid_conversation_id() -> None:
    with pytest.raises(ValueError, match='not a valid UUID'):
        PromptRequest(
            prompt='hello',
            fingerprint_id='fp-1',
            conversation_id='not-a-uuid',
        )


def test_prompt_request_accepts_valid_conversation_id() -> None:
    conversation_id = str(uuid4())

    dto = PromptRequest(
        prompt='hello',
        fingerprint_id='fp-1',
        conversation_id=conversation_id,
    )

    assert dto.conversation_id == conversation_id
