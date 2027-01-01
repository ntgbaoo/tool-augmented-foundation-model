from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from model_service.src.service.sagemaker.sagemaker_model import (
    SageMakerTrainingJobConfig,
)


class InferenceRequestBase(BaseModel):
    """Fields shared by every model-specific inference request."""

    model_id: str = Field(description='Model id')


class InferenceResponseBase(BaseModel):
    """Fields shared by every model-specific inference response."""

    model_id: str = Field(description='Model id')


@runtime_checkable
class InferencableModel(Protocol):
    """A registered model that can run inference."""

    @classmethod
    def get_model_id(cls) -> str:
        """Return the id clients send to select this model."""
        ...

    def invoke(self, data: InferenceRequestBase) -> InferenceResponseBase:
        """Run inference for one request."""
        ...

    @classmethod
    def get_inference_request_model(cls) -> type[InferenceRequestBase]:
        """Return the Pydantic request model for this model."""
        ...

    @classmethod
    def get_inference_response_model(cls) -> type[InferenceResponseBase]:
        """Return the Pydantic response model for this model."""
        ...


class FinetuneRequestBase(BaseModel):
    """Fields shared by every model-specific finetune request."""

    model_id: str = Field(description='Model id')
    model_package_group: str = Field(
        description='SageMaker model package group that receives the trained artifact',
        min_length=1,
    )
    job_name: str = Field(description='Name of the finetune job')
    hyperparameters: dict[str, Any] = Field(
        default_factory=dict,
        description='Finetune hyperparameters',
    )
    sagemaker_training_job_config: SageMakerTrainingJobConfig = Field(
        description='SageMaker training job configuration',
    )


class FinetuneResponseBase(BaseModel):
    """Fields shared by every model-specific finetune response."""

    model_id: str = Field(description='Model id')
    job_name: str = Field(description='Name of finetune job')


@runtime_checkable
class FinetunableModel(Protocol):
    """A registered model that can be finetuned."""

    @classmethod
    def get_model_id(cls) -> str:
        """Return the id clients send to select this model."""
        ...

    @classmethod
    def get_sagemaker_finetune_script_path(cls) -> Path:
        """Return the local SageMaker fine-tune script for this model."""
        ...

    def finetune(self, data: FinetuneRequestBase) -> FinetuneResponseBase:
        """Finetune the model and return the training result."""
        ...

    @classmethod
    def get_finetune_request_model(cls) -> type[FinetuneRequestBase]:
        """Return the Pydantic finetune request model for this model."""
        ...

    @classmethod
    def get_finetune_response_model(cls) -> type[FinetuneResponseBase]:
        """Return the Pydantic finetune response model for this model."""
        ...


class BaseRegisteredModel(ABC, BaseModel):
    """Base class for models registered with ``ModelRegistry``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @classmethod
    @abstractmethod
    def get_model_id(cls) -> str:
        """Return the id clients send to select this model."""
        ...
