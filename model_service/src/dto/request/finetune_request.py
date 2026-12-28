from typing import TYPE_CHECKING, Optional

from pydantic import Field, model_validator

from model_service.src.dto.request.request_base import RequestBase
from model_service.src.service.model.registry import DEFAULT_MODEL_REGISTRY

if TYPE_CHECKING:
    from model_service.src.service.model.model_definition.base import (
        FinetuneRequestBase,
    )

    ModelSpecificFinetuneRequest = FinetuneRequestBase
else:
    ModelSpecificFinetuneRequest = DEFAULT_MODEL_REGISTRY.finetune_request_union


class FinetuneRequest(RequestBase):
    """Body for ``POST /finetune``.

    Provide either ``yaml`` or ``model_specific_finetune_request``.
    """

    model_id: str = Field(description='Model id')
    yaml: Optional[str] = Field(
        default=None,
        description=(
            'YAML config name. Must be omitted when '
            'model_specific_finetune_request is provided.'
        ),
    )
    model_specific_finetune_request: Optional[ModelSpecificFinetuneRequest] = Field(
        default=None,
        description='Custom finetune request',
    )

    @model_validator(mode='after')
    def validate_request(self) -> 'FinetuneRequest':
        """Require exactly one of ``yaml`` or a model-specific body."""
        has_yaml = self.yaml is not None and self.yaml.strip() != ''
        nested_request = self.model_specific_finetune_request
        has_body = nested_request is not None
        if has_yaml == has_body:
            raise ValueError(
                'Provide either yaml or model_specific_finetune_request, not both.'
            )
        if nested_request is not None and nested_request.model_id != self.model_id:
            raise ValueError(
                'model_id must match model_specific_finetune_request.model_id'
            )
        return self
