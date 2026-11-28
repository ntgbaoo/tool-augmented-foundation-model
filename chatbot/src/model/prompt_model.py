from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, field_validator

from chatbot.src.dto.response.prompt_streaming_response import (
    PromptStreamingEventResponse,
)
from chatbot.src.utils.str_util import is_valid_uuid


class PromptRequestStatus(str, Enum):
    PROCESSING = 'processing'
    COMPLETED = 'completed'
    FAILED = 'failed'


class PromptRequestModel(BaseModel):
    r"""Prompt request model.

    Attributes:
        fingerprint_id: Client fingerprint that owns the conversation.
        prompt_request_id: The id of the prompt request.
        conversation_id: Conversation this request belongs to.
        prompt: The prompt.
        status: The status of the prompt request.
        error_message: The error message if the prompt request failed.
        created_at: The timestamp of the prompt request creation.
        updated_at: The timestamp of the prompt request update.

    """

    fingerprint_id: str
    prompt_request_id: str
    conversation_id: str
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
    r"""Persisted LLM response for a completed prompt request.

    Attributes:
        prompt_request_id: Owning prompt request.
        response: Final assistant text.
        prompt_response_id: Primary key of the response row.
        created_at: Insert timestamp from the database.
    """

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


class PromptRequestResponsePairModel(BaseModel):
    r"""One completed prompt request and its matching response.

    Attributes:
        index: Zero-based position in chronological conversation order.
        request: Completed prompt request.
        response: Stored assistant response for that request.
    """

    index: int
    request: PromptRequestModel
    response: PromptResponseModel


class ConversationModel(BaseModel):
    r"""Completed turns for one conversation owned by a fingerprint.

    Attributes:
        conversation_id: Conversation these pairs belong to.
        conversation: Completed request-response pairs in chronological order.
    """

    conversation_id: str
    conversation: List[PromptRequestResponsePairModel]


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
