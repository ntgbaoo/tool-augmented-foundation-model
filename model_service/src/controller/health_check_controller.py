import logging
from typing import List

from fastapi import Request, status
from fastapi.responses import JSONResponse

from model_service.src.controller.controller_base import ControllerBase, HttpMethod


class HealthyCheckController(ControllerBase):
    """Controller for the health check endpoint: /health."""

    @property
    def path(self) -> str:
        return '/health'

    @property
    def description(self) -> str:
        return 'Health check endpoint'

    @property
    def tags(self) -> List[str]:
        return ['v1']

    @property
    def methods(self) -> List[str]:
        return [HttpMethod.GET.value]

    def handle(self, request: Request) -> JSONResponse:
        logging.info('HealthyCheckController: Health check request received')
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={'status': 'healthy'},
        )
