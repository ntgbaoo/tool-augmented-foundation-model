from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field

from model_service.src.dto.request.inference_request import (
    ModelSpecificInferenceRequest,
)
from model_service.src.dto.response.inference_response import (
    ModelSpecificInferenceResponse,
)


class InferenceRequestStatus(str, Enum):
    """Lifecycle of a stored inference request."""

    PROCESSING = 'processing'
    SUCCEED = 'succeed'
    FAILED = 'failed'


class InferenceRequestModel(BaseModel):
    """Persisted inference request."""

    inference_request_id: UUID = Field(description='Id of the inference request')
    status: InferenceRequestStatus = Field(description='Current request status')
    model_id: str = Field(description='Model id')
    model_specific_inference_request: ModelSpecificInferenceRequest = Field(
        description='Request body for the selected model',
    )
    origin: str = Field(description='Client identity')
    created_at: datetime = Field(description='When the request was stored')
    updated_at: datetime = Field(description='When the request was last updated')


class InferenceResponseModel(BaseModel):
    """Persisted inference result."""

    inference_request_id: UUID = Field(description='Id of the inference request')
    inference_response_id: UUID = Field(description='Id of the inference response')
    model_specific_inference_response: Optional[ModelSpecificInferenceResponse] = Field(
        description='Prediction returned by the selected model',
    )
    has_failure: bool = Field(description='Whether inference failed')
    failure_reason: Optional[str] = Field(description='Why inference failed')
    created_at: datetime = Field(description='When the response was stored')
    updated_at: datetime = Field(description='When the response was last updated')
