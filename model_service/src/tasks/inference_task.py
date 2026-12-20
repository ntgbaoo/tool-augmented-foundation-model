import logging
from uuid import UUID

from tenacity import retry, stop_after_attempt, wait_fixed

from model_service.src.celery_app import celery
from model_service.src.model.inference_model import InferenceRequestStatus
from model_service.src.service.service_container import ServiceContainer

SAVE_RESULT_ATTEMPTS = 3
SAVE_RESULT_WAIT_SECONDS = 2


@retry(
    stop=stop_after_attempt(SAVE_RESULT_ATTEMPTS),
    wait=wait_fixed(SAVE_RESULT_WAIT_SECONDS),
    reraise=True,
)
def _save_successful_response(
    inference_repository,
    inference_request_id: UUID,
    inference_response,
):
    """Persist a successful inference result.

    Retries transient save failures before the caller marks the request failed.
    """
    return inference_repository.complete_inference_request(
        inference_request_id=inference_request_id,
        has_failure=False,
        inference_response=inference_response,
        status=InferenceRequestStatus.SUCCEED,
    )


@celery.task(name='model_service.src.tasks.inference_task.process_inference_request')
def process_inference_request(inference_request_id: str) -> str | None:
    """Run inference for a stored request and persist the outcome.

    Args:
        inference_request_id: Id created by ``POST /inference``.

    Returns:
        str | None: JSON prediction on success, or ``None`` when inference fails.
    """
    logging.info(
        f'process_inference_request: Processing inference request {inference_request_id}'
    )

    service_container = ServiceContainer.get()
    request_id = UUID(inference_request_id)

    inference_repository = service_container.inference_repository
    inference_service = service_container.inference_service

    logging.info(
        f'process_inference_request : Retrieving inference request meta data for {inference_request_id}'
    )

    inference_request = inference_repository.get_request(request_id)

    logging.info(
        'process_inference_request: Handing off inference request to the service'
    )
    try:
        inference_response = inference_service.invoke_inference(
            model_id=inference_request.model_id,
            request=inference_request.model_specific_inference_request,
        )
    except Exception as exc:
        inference_repository.complete_inference_request(
            inference_request_id=request_id,
            has_failure=True,
            inference_response=None,
            failure_reason=str(exc),
            status=InferenceRequestStatus.FAILED,
        )
        return None

    try:
        inference_response_model = _save_successful_response(
            inference_repository,
            request_id,
            inference_response,
        )
    except Exception as exc:
        logging.exception(
            'process_inference_request: failed to save result for %s',
            inference_request_id,
        )
        inference_repository.complete_inference_request(
            inference_request_id=request_id,
            has_failure=True,
            inference_response=None,
            failure_reason=str(exc),
            status=InferenceRequestStatus.FAILED,
        )
        return None

    return inference_response_model.model_specific_inference_response.model_dump_json()
