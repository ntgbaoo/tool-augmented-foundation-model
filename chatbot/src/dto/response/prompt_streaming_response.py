from enum import Enum
from typing import Annotated, Literal, Union

from pydantic import Field

from chatbot.src.dto.response.response_base import ResponseBase


class PromptStreamEventType(str, Enum):
    """Discriminator values for prompt progress SSE payloads."""

    TOOL_CALL = 'tool_call'
    RESPONSE_DELTA = 'response_delta'
    COMPLETE_RESPONSE = 'complete_response'
    FAILED = 'failed'


class ToolCallEvent(ResponseBase):
    """User-visible rationale before an expert tool runs."""

    event_type: Literal[PromptStreamEventType.TOOL_CALL]
    reasoning: str = Field(..., min_length=1)


class ResponseDeltaEvent(ResponseBase):
    """Incremental assistant text from the agent stream."""

    event_type: Literal[PromptStreamEventType.RESPONSE_DELTA]
    response_delta: str = Field(..., min_length=1)


class CompleteResponseEvent(ResponseBase):
    """Terminal event with the full assistant reply."""

    event_type: Literal[PromptStreamEventType.COMPLETE_RESPONSE]
    complete_response: str = Field(..., min_length=1)


class FailedEvent(ResponseBase):
    """Terminal event when the prompt task or agent run fails."""

    event_type: Literal[PromptStreamEventType.FAILED]
    message: str = Field(..., min_length=1)


PromptStreamingEventResponse = Annotated[
    Union[ToolCallEvent, ResponseDeltaEvent, CompleteResponseEvent, FailedEvent],
    Field(discriminator='event_type'),
]
