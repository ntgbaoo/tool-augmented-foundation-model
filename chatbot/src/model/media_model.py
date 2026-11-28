from datetime import datetime

from pydantic import BaseModel, field_validator

from chatbot.src.dto.request.media import MediaKind
from chatbot.src.utils.str_util import is_valid_uuid


class MediaModel(BaseModel):
    r"""Media model.

    Attributes:
        request_media_id: The id of the media.
        prompt_request_id: The id of the prompt request.
        content_type: The content type of the media.
        data: The data of the media - base64 encoded.
        kind: The kind of the media.
        created_at: The timestamp of the media creation.
    """

    request_media_id: str
    prompt_request_id: str
    content_type: str
    data: bytes
    kind: MediaKind
    created_at: datetime

    @field_validator('request_media_id', 'prompt_request_id', mode='after')
    @classmethod
    def validate_uuid(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not is_valid_uuid(value):
            raise ValueError('Invalid UUID')
        return value
