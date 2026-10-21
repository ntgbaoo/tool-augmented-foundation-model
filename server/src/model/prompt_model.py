from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, field_validator
from server.src.dto.response.prompt_streaming_response import (
    PromptStreamingEventResponse,
)
from server.src.utils.str_util import is_valid_uuid


class PromptRequestStatus(str, Enum):
    PROCESSING = 'processing'
    COMPLETED = 'completed'
    FAILED = 'failed'


class PromptRequestModel(BaseModel):
    r"""Prompt request model.

    Attributes:
        prompt_request_id: The id of the prompt request.
        prompt: The prompt.
        status: The status of the prompt request.
        error_message: The error message if the prompt request failed.
        created_at: The timestamp of the prompt request creation.
        updated_at: The timestamp of the prompt request update.

    """

    prompt_request_id: str
    prompt: str
    status: PromptRequestStatus
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    @field_validator('prompt_request_id', mode='after')
    @classmethod
    def validate_uuid(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not is_valid_uuid(value):
            raise ValueError('Invalid UUID')
        return value


class PromptResponseModel(BaseModel):
    prompt_request_id: str
    response: str
    prompt_response_id: str
    created_at: datetime

    @field_validator('prompt_response_id', 'prompt_request_id', mode='after')
    @classmethod
    def validate_uuid(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not is_valid_uuid(value):
            raise ValueError('Invalid UUID')
        return value


class PromptEventModel(BaseModel):
    r"""One persisted prompt progress event for SSE replay.

    Attributes:
        prompt_request_id: Owning prompt request.
        seq: Monotonic sequence number per request.
        event: Typed streaming payload (tool call, delta, terminal).
        created_at: Insert timestamp from the database.
    """

    prompt_request_id: str
    seq: int
    event: PromptStreamingEventResponse
    created_at: datetime

    @field_validator('prompt_request_id', mode='after')
    @classmethod
    def validate_uuid(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not is_valid_uuid(value):
            raise ValueError('Invalid UUID')
        return value
