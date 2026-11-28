from pydantic import Field, field_validator

from chatbot.src.dto.response.response_base import ResponseBase
from chatbot.src.utils.str_util import is_valid_uuid


class PromptResponse(ResponseBase):
    """Submit and Celery result payload identifying the request and conversation."""

    prompt_request_id: str = Field(
        ..., description='The id of the prompt request', min_length=1
    )

    conversation_id: str = Field(
        ..., description='Conversation id that prompt request belongs to.'
    )

    @field_validator('prompt_request_id', 'conversation_id', mode='after')
    @classmethod
    def validate_uuid_fields(cls, value: str | None) -> str | None:
        """Require ``prompt_request_id`` and ``conversation_id`` to be UUIDs.

        Args:
            value (str | None): Field value being validated.

        Returns:
            str | None: The same value when valid.

        Raises:
            ValueError: If value is set and is not a UUID.
        """
        if value is not None and not is_valid_uuid(value):
            raise ValueError('Invalid UUID')
        return value
