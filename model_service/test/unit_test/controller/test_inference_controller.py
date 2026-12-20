import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

from celery.exceptions import TimeoutError as CeleryTimeoutError
from fastapi import status

from model_service.src.controller.inference_controller import InferenceController
from model_service.src.dto.request.inference_request import InferenceRequest
from model_service.src.model.inference_model import (
    InferenceRequestModel,
    InferenceRequestStatus,
)

MODEL_ID = 'google/efficientnet-b0'


def _request() -> InferenceRequest:
    return InferenceRequest.model_validate(
        {
            'model_id': MODEL_ID,
            'origin': 'web',
            'model_specific_inference_request': {'s3_key': 'images/cat.jpg'},
        }
    )


def _stored_request(request: InferenceRequest) -> InferenceRequestModel:
    now = datetime.now(timezone.utc)
    return InferenceRequestModel(
        inference_request_id=uuid4(),
        status=InferenceRequestStatus.PROCESSING,
        model_id=request.model_id,
        model_specific_inference_request=request.model_specific_inference_request,
        origin=request.origin,
        created_at=now,
        updated_at=now,
    )


def test_handle_returns_prediction() -> None:
    request = _request()
    stored = _stored_request(request)
    repository = MagicMock()
    repository.initialize_request.return_value = stored
    async_result = MagicMock()
    async_result.get.return_value = json.dumps(
        {
            'model_id': MODEL_ID,
            'predicted_label': 'tabby',
            'confidence': 0.8,
        }
    )

    with patch(
        'model_service.src.controller.inference_controller.process_inference_request.delay',
        return_value=async_result,
    ) as mock_delay:
        response = InferenceController(repository).handle(request)

    assert response.status_code == status.HTTP_200_OK
    assert json.loads(response.body)['model_specific_inference_response'] == {
        'model_id': MODEL_ID,
        'predicted_label': 'tabby',
        'confidence': 0.8,
    }
    mock_delay.assert_called_once_with(str(stored.inference_request_id))


def test_handle_returns_gateway_timeout() -> None:
    request = _request()
    repository = MagicMock()
    repository.initialize_request.return_value = _stored_request(request)
    async_result = MagicMock()
    async_result.get.side_effect = CeleryTimeoutError()

    with patch(
        'model_service.src.controller.inference_controller.process_inference_request.delay',
        return_value=async_result,
    ):
        response = InferenceController(repository).handle(request)

    assert response.status_code == status.HTTP_504_GATEWAY_TIMEOUT


def test_handle_returns_server_error_when_task_returns_none() -> None:
    request = _request()
    repository = MagicMock()
    repository.initialize_request.return_value = _stored_request(request)
    async_result = MagicMock()
    async_result.get.return_value = None

    with patch(
        'model_service.src.controller.inference_controller.process_inference_request.delay',
        return_value=async_result,
    ):
        response = InferenceController(repository).handle(request)

    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
