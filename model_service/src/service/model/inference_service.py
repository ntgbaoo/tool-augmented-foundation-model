from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from model_service.src.exception.model import (
    InferenceServiceException,
    ModelNotSupportException,
)
from model_service.src.service.model.model_definition.base import (
    BaseRegisteredModel,
    InferencableModel,
    InferenceRequestBase,
    InferenceResponseBase,
)
from model_service.src.service.model.registry import DEFAULT_MODEL_REGISTRY
from model_service.src.service.s3.s3_client import S3Client


class InferenceService(BaseModel):
    """Builds registered models and runs inference for a model id."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    s3_client: S3Client = Field(description='S3 client shared with inference models')
    pretrain_models_path: Path = Field(
        description='Directory that holds local model weights',
    )

    _inference_ready_model_register: dict[str, InferencableModel] = PrivateAttr(
        default_factory=dict
    )

    def model_post_init(self, __context: Any) -> None:
        """Construct each registered inference model."""
        model_registry = DEFAULT_MODEL_REGISTRY

        for model_cls in model_registry.get_registered_model():
            if issubclass(model_cls, InferencableModel):
                if model_cls.get_model_id() in self._inference_ready_model_register:
                    raise InferenceServiceException(
                        internal_error_message=f'Duplicted registered inferencable model ids {model_cls.get_model_id()}'
                    )

                model = cast(InferencableModel, self._init_model(model_cls))
                self._inference_ready_model_register[model_cls.get_model_id()] = model

    def _init_model(self, model: type[BaseRegisteredModel]) -> BaseRegisteredModel:
        """Build one model from the matching fields on this service."""
        kwargs = {}
        for name, field in model.model_fields.items():
            expected_field_type = field.annotation
            if not isinstance(expected_field_type, type):
                raise InferenceServiceException(
                    internal_error_message=f'Field {name} has unsupported annotation {expected_field_type}'
                )

            inference_service_field = getattr(self, name, None)
            if inference_service_field is None:
                raise InferenceServiceException(
                    internal_error_message=f'Missing field: {name} - type {expected_field_type}'
                )
            if not isinstance(inference_service_field, expected_field_type):
                raise InferenceServiceException(
                    internal_error_message=f'Field {name} has type mismatch - {type(inference_service_field)}(inference service) v.s. {expected_field_type} ({name}) '
                )
            kwargs[name] = inference_service_field

        return model(**kwargs)

    def invoke_inference(
        self, model_id: str, request: InferenceRequestBase
    ) -> InferenceResponseBase:
        """Run inference for ``model_id``.

        Args:
            model_id: Id of a registered inference model.
            request: Model-specific inference request.

        Returns:
            InferenceResponseBase: Prediction from the selected model.
        """
        if model_id not in self._inference_ready_model_register:
            supported = ', '.join(self._inference_ready_model_register)
            raise ModelNotSupportException(
                internal_error_message=f'Model {model_id} is not registered for inference',
                user_error_message=(
                    f'Model {model_id} not support for inference. '
                    f'Please select from {supported}'
                ),
            )

        try:
            return self._inference_ready_model_register[model_id].invoke(request)
        except Exception as e:
            raise InferenceServiceException(internal_error_message=str(e))
