import logging
from typing import List

from fastapi import Request, status
from fastapi.responses import JSONResponse
from typing_extensions import Optional, Type

from server.src.controller.ControllerBase import ControllerBase, HttpMethod
from server.src.dto.response.ResponseBase import ResponseBase


class HealthyCheckController(ControllerBase):
    @property
    def response_model(self) -> Optional[Type[ResponseBase]]:
        return None

    @property
    def methods(self) -> List[str]:
        return [HttpMethod.GET.value]

    def handle(self, request: Request) -> JSONResponse:
        logging.debug('Health check request received')
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={'status': 'healthy'},
        )
