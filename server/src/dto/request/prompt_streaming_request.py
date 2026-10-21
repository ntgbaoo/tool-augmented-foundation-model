from pydantic import Field
from server.src.dto.request.request_base import RequestBase


class PromptStreamingRequest(RequestBase):
    """Query parameters for ``GET /prompt/stream``."""

    prompt_request_id: str = Field(
        ...,
        description='Prompt request id returned from POST /prompt/submit',
    )
