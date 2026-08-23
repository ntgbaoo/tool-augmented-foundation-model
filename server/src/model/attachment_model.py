from datetime import datetime

from pydantic import BaseModel, field_validator
from server.src.dto.request.attachment import AttachmentKind
from server.src.utils.str_util import is_valid_uuid


class AttachmentModel(BaseModel):
    r"""Attachment model.

    Attributes:
        request_attachment_id: The id of the attachment.
        prompt_request_id: The id of the prompt request.
        content_type: The content type of the attachment.
        data: The data of the attachment - base64 encoded.
        kind: The kind of the attachment.
        created_at: The timestamp of the attachment creation.
    """

    request_attachment_id: str
    prompt_request_id: str
    content_type: str
    data: bytes
    kind: AttachmentKind
    created_at: datetime

    @field_validator('request_attachment_id', 'prompt_request_id', mode='after')
    @classmethod
    def validate_uuid(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not is_valid_uuid(value):
            raise ValueError('Invalid UUID')
        return value
