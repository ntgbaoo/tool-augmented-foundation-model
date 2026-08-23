import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from celery.exceptions import TimeoutError
from fastapi import status
from server.src.controller.prompt_controller import PromptController
from server.src.dto.request.prompt_request import PromptRequest
from server.src.exception.task_exception import PromptTaskTimeoutException
from server.src.model.prompt_model import PromptRequestModel, PromptRequestStatus


def _prompt_request_model() -> PromptRequestModel:
    now = datetime.now(timezone.utc)
    return PromptRequestModel(
        prompt_request_id=str(uuid4()),
        prompt='hello',
        status=PromptRequestStatus.PROCESSING,
        created_at=now,
        updated_at=now,
    )


def test_handle_returns_task_result_on_success() -> None:
    repository = MagicMock()
    prompt_request_model = _prompt_request_model()
    repository.initialize_prompt_request.return_value = (prompt_request_model, [])

    task_result = {
        'prompt_request_id': prompt_request_model.prompt_request_id,
        'prompt_response_id': str(uuid4()),
        'result': 'Processed prompt: hello',
    }
    async_result = MagicMock()
    async_result.get.return_value = task_result

    with patch(
        'server.src.controller.prompt_controller.process_prompt_request.delay',
        return_value=async_result,
    ) as mock_delay:
        controller = PromptController(repository)
        response = controller.handle(PromptRequest(prompt='hello'))

    assert response.status_code == status.HTTP_200_OK
    assert json.loads(response.body) == task_result
    mock_delay.assert_called_once_with(prompt_request_model.prompt_request_id)


def test_handle_raises_prompt_task_timeout_on_celery_timeout() -> None:
    repository = MagicMock()
    repository.initialize_prompt_request.return_value = (_prompt_request_model(), [])
    async_result = MagicMock()
    async_result.get.side_effect = TimeoutError()

    with patch(
        'server.src.controller.prompt_controller.process_prompt_request.delay',
        return_value=async_result,
    ):
        controller = PromptController(repository)
        with pytest.raises(PromptTaskTimeoutException):
            controller.handle(PromptRequest(prompt='hello'))
