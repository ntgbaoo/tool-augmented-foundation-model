import json
import logging
import uuid
from typing import List

from celery.exceptions import TimeoutError as CeleryTimeoutError
from fastapi import status
from fastapi.responses import JSONResponse

from model_service.src.controller.controller_base import ControllerBase, HttpMethod
from model_service.src.dto.request.inference_request import InferenceRequest
from model_service.src.dto.response.inference_response import InferenceResponse
from model_service.src.repository.inference_repository import InferenceRepository
from model_service.src.tasks.inference_task import process_inference_request

INFERENCE_TASK_TIMEOUT_SECONDS = 300


class InferenceController(ControllerBase[InferenceRequest]):
    """Runs inference for a registered model and returns the prediction."""

    def __init__(self, inference_repository: InferenceRepository) -> None:
        """Store the repository used to persist the request."""
        self.inference_repository = inference_repository

    @property
    def path(self) -> str:
        return '/inference'

    @property
    def description(self) -> str:
        return 'Submit an inference request for a registered model'

    @property
    def tags(self) -> List[str]:
        return ['v1']

    @property
    def methods(self) -> List[str]:
        return [HttpMethod.POST.value]

    def handle(self, request: InferenceRequest) -> JSONResponse:
        """Persist the request, wait for the Celery task, and return the prediction.

        Args:
            request: Model id, origin, and the model-specific body.

        Returns:
            JSONResponse: 200 with the prediction, 504 on timeout, or 500 on failure.
        """
        inference_request_id = uuid.uuid4()
        logging.info(
            'InferenceController: Received inference request %s for model %s',
            inference_request_id,
            request.model_id,
        )

        request_model = self.inference_repository.initialize_request(
            inference_request_id=inference_request_id,
            request=request,
        )

        try:
            prediction = process_inference_request.delay(
                str(request_model.inference_request_id),
            ).get(timeout=INFERENCE_TASK_TIMEOUT_SECONDS)
        except CeleryTimeoutError:
            return JSONResponse(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                content={'detail': 'Inference timed out'},
            )

        if prediction is None:
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={'detail': 'Inference failed'},
            )

        if isinstance(prediction, str):
            prediction = json.loads(prediction)

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=InferenceResponse.model_validate(
                {'model_specific_inference_response': prediction},
            ).model_dump(mode='json'),
        )
