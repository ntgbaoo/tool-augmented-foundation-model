from typing import List, Optional

from pydantic import Field, field_validator

from chatbot.src.dto.request.media import MediaUnion
from chatbot.src.dto.request.request_base import RequestBase
from chatbot.src.global_config import GlobalConfig
from chatbot.src.utils.str_util import is_valid_uuid

global_config = GlobalConfig()


class PromptRequest(RequestBase):
    """Body for ``POST /prompt/submit``.

    ``conversation_id`` is null on the first turn; later turns reuse the id
    returned from submit. ``fingerprint_id`` binds the conversation to a client.
    """

    fingerprint_id: str = Field(
        ...,
        description='Fingerprint id for a user',
        min_length=1,
    )

    conversation_id: Optional[str] = Field(
        default=None, description='conversation id. Can be none for the first request'
    )

    prompt: str = Field(
        ...,
        description='The prompt to send to the LLM',
        min_length=1,
        max_length=global_config.prompt_max_length,
    )

    media: Optional[List[MediaUnion]] = Field(
        default=None,
        description='Optional media included with the prompt',
    )

    @field_validator('conversation_id', mode='after')
    @classmethod
    def validate_conversation_id(cls, value: str | None) -> str | None:
        """Require a UUID when a conversation id is provided.

        Args:
            value (str | None): Submitted conversation id, or None for a new chat.

        Returns:
            str | None: The same value when valid.

        Raises:
            ValueError: If value is set and is not a UUID.
        """
        if value is not None and not is_valid_uuid(value):
            raise ValueError('Conversation id is not a valid UUID')
        return value
