import secrets
from typing import Annotated, List

from fastapi import Header, HTTPException
from fastapi.responses import JSONResponse

from model_service.src.controller.controller_base import ControllerBase, HttpMethod
from model_service.src.dto.request.finetune_request import FinetuneRequest
from model_service.src.service.model.model_service import ModelService


class FinetuneController(ControllerBase[FinetuneRequest]):
    """Submits a fine-tune job for a registered model."""

    def __init__(self, model_service: ModelService, api_token: str) -> None:
        """Store the model service and the bearer token required by this endpoint.

        Args:
            model_service: Service that starts fine-tune jobs.
            api_token: Expected bearer token. An empty value disables the endpoint.
        """
        self.model_service = model_service
        self.api_token = api_token

    @property
    def path(self) -> str:
        """Return the HTTP path for this controller."""
        return '/finetune'

    @property
    def description(self) -> str:
        """Return the OpenAPI description for this endpoint."""
        return 'Submit a finetune request for a registered model'

    @property
    def tags(self) -> List[str]:
        """Return the OpenAPI tags for this endpoint."""
        return ['v1']

    @property
    def methods(self) -> List[str]:
        """Return the HTTP methods accepted by this endpoint."""
        return [HttpMethod.POST.value]

    def handle(
        self,
        request: FinetuneRequest,
        authorization: Annotated[str | None, Header()] = None,
    ) -> JSONResponse:
        """Validate the bearer token and start a fine-tune job.

        Args:
            request: Model id plus either a YAML config name or a model-specific body.
            authorization: ``Authorization`` header that must contain a bearer token.

        Returns:
            JSONResponse: 202 with the fine-tune job response.

        Raises:
            HTTPException: If the token is missing, invalid, or not configured.
        """
        self._validate_bearer_token(authorization)
        result = self.model_service.finetune_start(request)
        return JSONResponse(status_code=202, content=result.model_dump())

    def _validate_bearer_token(self, authorization: str | None) -> None:
        """Reject the request when the bearer token is missing or invalid.

        Args:
            authorization: Raw ``Authorization`` header value.

        Raises:
            HTTPException: If the token is not configured, missing, or does not match.
        """
        if not self.api_token:
            raise HTTPException(
                status_code=500,
                detail='Finetune token is not configured',
            )
        prefix = 'Bearer '
        if authorization is None or not authorization.startswith(prefix):
            raise HTTPException(status_code=401, detail='Missing bearer token')
        token = authorization[len(prefix) :]
        if not secrets.compare_digest(token, self.api_token):
            raise HTTPException(status_code=401, detail='Invalid bearer token')
