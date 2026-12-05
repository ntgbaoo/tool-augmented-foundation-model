from typing import List

from fastapi import status
from fastapi.responses import JSONResponse

from model_service.src.controller.controller_base import ControllerBase, HttpMethod
from model_service.src.dto.request.inference_request import InferenceRequest


class InferenceController(ControllerBase[InferenceRequest]):
    @property
    def path(self) -> str:
        return '/inference'

    @property
    def description(self) -> str:
        return 'Models Inference endpoints for all registered model'

    @property
    def tags(self) -> List[str]:
        return ['v1']

    @property
    def methods(self) -> List[str]:
        return [HttpMethod.GET.value]

    def handle(self, request: InferenceRequest) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={'model_id': request.model_id},
        )
