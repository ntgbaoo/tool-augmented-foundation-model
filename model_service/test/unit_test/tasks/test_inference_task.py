from unittest.mock import MagicMock, patch
from uuid import uuid4

from tenacity import wait_none

from model_service.src.model.inference_model import InferenceRequestStatus
from model_service.src.tasks.inference_task import (
    _save_successful_response,
    process_inference_request,
)


def _container() -> tuple[MagicMock, MagicMock]:
    container = MagicMock()
    request_id = uuid4()
    stored = MagicMock()
    stored.model_id = 'google/efficientnet-b0'
    stored.model_specific_inference_request = MagicMock(name='payload')
    container.inference_repository.get_request.return_value = stored
    return container, request_id


def test_process_inference_request_passes_model_payload() -> None:
    container, request_id = _container()
    prediction = MagicMock()
    container.inference_service.invoke_inference.return_value = prediction
    saved = MagicMock()
    saved.model_specific_inference_response.model_dump_json.return_value = (
        '{"ok": true}'
    )
    container.inference_repository.complete_inference_request.return_value = saved

    with patch(
        'model_service.src.tasks.inference_task.ServiceContainer.get',
        return_value=container,
    ):
        result = process_inference_request(str(request_id))

    stored = container.inference_repository.get_request.return_value
    container.inference_service.invoke_inference.assert_called_once_with(
        model_id=stored.model_id,
        request=stored.model_specific_inference_request,
    )
    assert result == '{"ok": true}'


def test_process_inference_request_marks_failure_when_model_raises() -> None:
    container, request_id = _container()
    container.inference_service.invoke_inference.side_effect = RuntimeError('boom')

    with patch(
        'model_service.src.tasks.inference_task.ServiceContainer.get',
        return_value=container,
    ):
        result = process_inference_request(str(request_id))

    assert result is None
    container.inference_repository.complete_inference_request.assert_called_once_with(
        inference_request_id=request_id,
        has_failure=True,
        inference_response=None,
        failure_reason='boom',
        status=InferenceRequestStatus.FAILED,
    )


def test_process_inference_request_marks_failure_when_save_fails() -> None:
    container, request_id = _container()
    container.inference_service.invoke_inference.return_value = MagicMock()
    original_wait = _save_successful_response.retry.wait
    _save_successful_response.retry.wait = wait_none()
    try:
        with (
            patch(
                'model_service.src.tasks.inference_task.ServiceContainer.get',
                return_value=container,
            ),
            patch(
                'model_service.src.tasks.inference_task._save_successful_response',
                side_effect=RuntimeError('db down'),
            ),
        ):
            result = process_inference_request(str(request_id))
    finally:
        _save_successful_response.retry.wait = original_wait

    assert result is None
    container.inference_repository.complete_inference_request.assert_called_once_with(
        inference_request_id=request_id,
        has_failure=True,
        inference_response=None,
        failure_reason='db down',
        status=InferenceRequestStatus.FAILED,
    )
