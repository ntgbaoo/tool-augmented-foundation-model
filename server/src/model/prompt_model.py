from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, field_validator
from server.src.utils.str_util import is_valid_uuid


class PromptRequestStatus(str, Enum):
    PROCESSING = 'processing'
    COMPLETED = 'completed'
    FAILED = 'failed'


class PromptRequestModel(BaseModel):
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
