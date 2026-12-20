from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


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


@runtime_checkable
class FinetunableModel(Protocol):
    """A registered model that can be finetuned."""

    @classmethod
    def get_model_id(cls) -> str:
        """Return the id clients send to select this model."""
        ...

    def finetune(self, data: BaseModel) -> BaseModel:
        """Finetune the model and return the training result."""
        ...


class BaseRegisteredModel(ABC, BaseModel):
    """Base class for models registered with ``ModelRegistry``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @classmethod
    @abstractmethod
    def get_model_id(cls) -> str:
        """Return the id clients send to select this model."""
        ...
