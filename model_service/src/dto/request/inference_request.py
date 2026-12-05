from pydantic import Field

from model_service.src.dto.request.request_base import RequestBase


class InferenceRequest(RequestBase):
    model_id: str = Field(description='Model id')
