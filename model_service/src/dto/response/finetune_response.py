from typing import TYPE_CHECKING

from pydantic import Field

from model_service.src.dto.response.response_base import ResponseBase
from model_service.src.service.model.registry import DEFAULT_MODEL_REGISTRY

if TYPE_CHECKING:
    from model_service.src.service.model.model_definition.base import (
        FinetuneResponseBase,
    )

    ModelSpecificFinetuneResponse = FinetuneResponseBase
else:
    ModelSpecificFinetuneResponse = DEFAULT_MODEL_REGISTRY.finetune_response_union


class InferenceResponse(ResponseBase):
    """Prediction returned by ``POST /inference``."""

    model_specific_inference_response: ModelSpecificFinetuneResponse = Field(
        description='Response body returned by the selected model',
    )
