from typing import TYPE_CHECKING

from pydantic import Field, model_validator

from model_service.src.dto.request.request_base import RequestBase
from model_service.src.service.model.registry import DEFAULT_MODEL_REGISTRY

if TYPE_CHECKING:
    from model_service.src.service.model.model_definition.base import (
        InferenceRequestBase,
    )

    ModelSpecificInferenceRequest = InferenceRequestBase
else:
    ModelSpecificInferenceRequest = DEFAULT_MODEL_REGISTRY.inference_request_union


class InferenceRequest(RequestBase):
    """Body for ``POST /inference``.

    ``model_id`` must match ``model_specific_inference_request.model_id``.
    """

    model_id: str = Field(description='Model id')
    origin: str = Field(description='Client identity')
    model_specific_inference_request: ModelSpecificInferenceRequest = Field(
        description='Request body for the selected model',
    )

    @model_validator(mode='after')
    def match_model_id(self) -> 'InferenceRequest':
        """Reject the request when the two model ids differ."""
        if self.model_specific_inference_request.model_id != self.model_id:
            raise ValueError(
                'model_id must match model_specific_inference_request.model_id'
            )
        return self
