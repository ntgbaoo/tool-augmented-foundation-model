from pydantic import Field, field_validator

from chatbot.src.dto.request.request_base import RequestBase
from chatbot.src.utils.str_util import is_valid_uuid


class PromptStreamingRequest(RequestBase):
    """Query parameters for ``GET /prompt/stream``."""

    prompt_request_id: str = Field(
        ...,
        description='Prompt request id returned from POST /prompt/submit',
    )

    @field_validator('prompt_request_id', mode='after')
    @classmethod
    def validate_prompt_request_id(cls, value: str | None) -> str | None:
        """Require ``prompt_request_id`` to be a UUID.

        Args:
            value (str | None): Query parameter value.

        Returns:
            str | None: The same value when valid.

        Raises:
            ValueError: If value is set and is not a UUID.
        """
        if value is not None and not is_valid_uuid(value):
            raise ValueError('Prompt request id is not a valid UUID')
        return value
