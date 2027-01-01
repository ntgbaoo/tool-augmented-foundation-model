import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from model_service.src.dto.request.finetune_request import FinetuneRequest
from model_service.src.exception.model import (
    ModelNotSupportException,
    ModelServiceException,
)
from model_service.src.service.model.model_definition.base import (
    BaseRegisteredModel,
    FinetunableModel,
    FinetuneRequestBase,
    FinetuneResponseBase,
    InferencableModel,
    InferenceRequestBase,
    InferenceResponseBase,
)
from model_service.src.service.model.registry import DEFAULT_MODEL_REGISTRY
from model_service.src.service.model.s3_model_weight_resolver import (
    S3ModelWeightResolver,
)
from model_service.src.service.s3.s3_client import S3Client
from model_service.src.service.sagemaker.sagemaker_client import SageMakerClient
from model_service.src.utils.yaml_util import load_config

_SAGEMAKER_JOB_NAME_MAX_LENGTH = 63
_JOB_NAME_TIMESTAMP_FORMAT = '%Y-%m-%d-%H-%M-%S'


class ModelService(BaseModel):
    """Builds registered models and runs inference or fine-tune jobs."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    s3_client: S3Client = Field(description='S3 client shared with inference models')

    sagemaker_client: SageMakerClient = Field(
        description='SageMaker client shared with registered models',
    )
    root_s3_sagemaker_submit_directory: str = Field(
        description='S3 URI prefix for uploaded SageMaker training scripts',
    )
    s3_model_weight_resolver: S3ModelWeightResolver = Field(
        description='Resolver that keeps local model weights up to date',
    )
    finetune_configs_path: Path = Field(
        default=Path('model_service/src/service/model/finetune_config'),
        description='Directory that stores finetune YAML configs',
    )

    _inference_ready_model_register: dict[str, InferencableModel] = PrivateAttr(
        default_factory=dict
    )

    _finetune_ready_model_register: dict[str, FinetunableModel] = PrivateAttr(
        default_factory=dict
    )

    def model_post_init(self, __context: Any) -> None:
        """Construct each registered inference and fine-tune model."""
        model_registry = DEFAULT_MODEL_REGISTRY

        for model_cls in model_registry.get_registered_model():
            model = self._init_model(model_cls)
            if issubclass(model_cls, InferencableModel):
                if model_cls.get_model_id() in self._inference_ready_model_register:
                    raise ModelServiceException(
                        internal_error_message=f'Duplicated registered inferencable model ids {model_cls.get_model_id()}'
                    )
                inferencable_model = cast(InferencableModel, model)
                self._inference_ready_model_register[model_cls.get_model_id()] = (
                    inferencable_model
                )

            if issubclass(model_cls, FinetunableModel):
                if model_cls.get_model_id() in self._finetune_ready_model_register:
                    raise ModelServiceException(
                        internal_error_message=f'Duplicated registered finetunable model ids {model_cls.get_model_id()}'
                    )
                finetunable_model = cast(FinetunableModel, model)
                self._finetune_ready_model_register[model_cls.get_model_id()] = (
                    finetunable_model
                )

    def _init_model(self, model: type[BaseRegisteredModel]) -> BaseRegisteredModel:
        """Build one model from the matching fields on this service."""
        kwargs = {}
        for name, field in model.model_fields.items():
            expected_field_type = field.annotation
            if not isinstance(expected_field_type, type):
                raise ModelServiceException(
                    internal_error_message=f'Field {name} has unsupported annotation {expected_field_type}'
                )

            model_service_field = getattr(self, name, None)
            if model_service_field is None:
                raise ModelServiceException(
                    internal_error_message=f'Missing field: {name} - type {expected_field_type}'
                )
            if not isinstance(model_service_field, expected_field_type):
                raise ModelServiceException(
                    internal_error_message=f'Field {name} has type mismatch - {type(model_service_field)}(model service) v.s. {expected_field_type} ({name}) '
                )
            kwargs[name] = model_service_field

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
            raise ModelServiceException(internal_error_message=str(e))

    def finetune_start(self, request: FinetuneRequest) -> FinetuneResponseBase:
        """Start a fine-tune job for ``request.model_id``.

        Args:
            request: Model id plus either a YAML config name or a model-specific body.

        Returns:
            FinetuneResponseBase: Job name returned by the selected model.

        Raises:
            ModelNotSupportException: If the model is not registered for fine-tune.
            ModelServiceException: If the YAML config is invalid or the job fails.
        """
        model_id = request.model_id
        if model_id not in self._finetune_ready_model_register:
            supported = ', '.join(self._finetune_ready_model_register)
            raise ModelNotSupportException(
                internal_error_message=f'Model {model_id} is not registered for finetune',
                user_error_message=(
                    f'Model {model_id} not support for finetune. '
                    f'Please select from {supported}'
                ),
            )

        try:
            model_request = self._resolve_finetune_request(request)
            unique_request = model_request.model_copy(
                update={
                    'job_name': self._unique_training_job_name(model_request.job_name),
                }
            )
            return self._finetune_ready_model_register[model_id].finetune(
                unique_request
            )
        except ModelServiceException:
            raise
        except Exception as e:
            raise ModelServiceException(internal_error_message=str(e))

    def _resolve_finetune_request(
        self, request: FinetuneRequest
    ) -> FinetuneRequestBase:
        """Return the model-specific fine-tune body from the request or YAML config.

        Args:
            request: Incoming fine-tune request.

        Returns:
            FinetuneRequestBase: Validated model-specific fine-tune request.

        Raises:
            ModelServiceException: If the YAML ``model_id`` does not match the request.
        """
        if request.model_specific_finetune_request is not None:
            return request.model_specific_finetune_request

        yaml_name = (request.yaml or '').strip()
        config_path = self._finetune_config_path(yaml_name)
        finetune_model = self._finetune_ready_model_register[request.model_id]
        loaded = load_config(
            config_path,
            finetune_model.get_finetune_request_model(),
        )
        if loaded.model_id != request.model_id:
            raise ModelServiceException(
                internal_error_message=(
                    f'YAML model_id {loaded.model_id} does not match '
                    f'request model_id {request.model_id}'
                )
            )
        return loaded

    def _finetune_config_path(self, yaml_name: str) -> Path:
        """Return the local path of a named fine-tune YAML config.

        Args:
            yaml_name: Config file name, with or without a ``.yaml`` / ``.yml`` suffix.

        Returns:
            Path: Existing YAML file under ``finetune_configs_path``.

        Raises:
            ModelServiceException: If the name is unsafe or the file is missing.
        """
        if not yaml_name or Path(yaml_name).name != yaml_name:
            raise ModelServiceException(
                internal_error_message=f'Invalid finetune YAML name: {yaml_name}'
            )
        file_name = (
            yaml_name
            if yaml_name.endswith(('.yaml', '.yml'))
            else (f'{yaml_name}.yaml')
        )
        config_path = self.finetune_configs_path / file_name
        if not config_path.is_file():
            raise ModelServiceException(
                internal_error_message=f'Finetune YAML not found: {config_path}'
            )
        return config_path

    @staticmethod
    def _unique_training_job_name(job_name: str) -> str:
        """Return a SageMaker-safe job name with a UTC timestamp suffix.

        Args:
            job_name: Caller-provided fine-tune job name.

        Returns:
            str: Sanitized name that fits SageMaker's 63-character limit.
        """
        timestamp = datetime.now(timezone.utc).strftime(_JOB_NAME_TIMESTAMP_FORMAT)
        sanitized = re.sub(r'[^a-zA-Z0-9]+', '-', job_name).strip('-')
        if not sanitized:
            sanitized = 'finetune'
        max_base_length = _SAGEMAKER_JOB_NAME_MAX_LENGTH - len(timestamp) - 1
        sanitized = sanitized[:max_base_length].strip('-') or 'finetune'
        return f'{sanitized}-{timestamp}'
