from datetime import datetime, timezone
from uuid import uuid4

import pytest

from chatbot.src.model.prompt_model import (
    PromptRequestModel,
    PromptRequestStatus,
    PromptResponseModel,
)


def _sample_request_row() -> dict:
    now = datetime.now(timezone.utc)
    return {
        'fingerprint_id': 'fp-1',
        'prompt_request_id': str(uuid4()),
        'conversation_id': str(uuid4()),
        'prompt': 'hello',
        'status': PromptRequestStatus.PROCESSING,
        'error_message': None,
        'created_at': now,
        'updated_at': now,
    }


def test_prompt_request_model_accepts_valid_uuid_string() -> None:
    model = PromptRequestModel.model_validate(_sample_request_row())

    assert model.status == PromptRequestStatus.PROCESSING
    assert model.prompt == 'hello'


def test_prompt_request_model_rejects_invalid_uuid() -> None:
    row = _sample_request_row()
    row['prompt_request_id'] = 'not-a-uuid'

    with pytest.raises(ValueError, match='Invalid UUID'):
        PromptRequestModel.model_validate(row)


def test_prompt_response_model_accepts_valid_uuid_strings() -> None:
    model = PromptResponseModel.model_validate(
        {
            'prompt_request_id': str(uuid4()),
            'prompt_response_id': str(uuid4()),
            'response': 'done',
            'created_at': datetime.now(timezone.utc),
        },
    )

    assert model.response == 'done'
