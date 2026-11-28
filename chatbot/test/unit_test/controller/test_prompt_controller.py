import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

from fastapi import status

from chatbot.src.controller.prompt_controller import PromptController
from chatbot.src.dto.request.prompt_request import PromptRequest
from chatbot.src.model.prompt_model import PromptRequestModel, PromptRequestStatus


def _prompt_request_model() -> PromptRequestModel:
    now = datetime.now(timezone.utc)
    return PromptRequestModel(
        fingerprint_id='fp-1',
        prompt_request_id=str(uuid4()),
        conversation_id=str(uuid4()),
        prompt='hello',
        status=PromptRequestStatus.PROCESSING,
        created_at=now,
        updated_at=now,
    )


def test_handle_returns_prompt_request_id_without_waiting_for_task() -> None:
    repository = MagicMock()
    prompt_request_model = _prompt_request_model()
    repository.initialize_prompt_request.return_value = (prompt_request_model, [])

    with patch(
        'chatbot.src.controller.prompt_controller.process_prompt_request.delay',
    ) as mock_delay:
        controller = PromptController(repository)
        response = controller.handle(
            PromptRequest(prompt='hello', fingerprint_id='fp-1'),
        )

    assert response.status_code == status.HTTP_200_OK
    assert json.loads(response.body) == {
        'prompt_request_id': prompt_request_model.prompt_request_id,
        'conversation_id': prompt_request_model.conversation_id,
    }
    mock_delay.assert_called_once_with(prompt_request_model.prompt_request_id)
