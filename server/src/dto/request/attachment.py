import base64
import binascii
from abc import ABC
from enum import Enum
from typing import Annotated, ClassVar, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AttachmentKind(str, Enum):
    IMAGE = 'image'
    AUDIO = 'audio'
    CSV = 'csv'


class Attachment(BaseModel, ABC):
    r"""Attachment model.

    Attributes:
        content_type: The content type of the attachment.
        data: The data of the attachment - base64 encoded.
        kind: The kind of the attachment.
    """

    content_type: str = Field(
        ...,
        description='The content type of the attachment',
        min_length=1,
        max_length=255,
        examples=[
            'image/png',
            'image/jpeg',
            'image/jpg',
            'image/webp',
        ],
    )
    data: bytes = Field(
        ...,
        description='The data of the attachment - base64 encoded',
        min_length=1,
    )
    kind: AttachmentKind = Field(
        ...,
        description='The kind of the attachment',
        examples=[
            AttachmentKind.IMAGE,
            AttachmentKind.AUDIO,
            AttachmentKind.CSV,
        ],
    )

    model_config = ConfigDict(extra='forbid')

    @property
    def size_bytes(self) -> int:
        return len(self.data)

    @field_validator('data', mode='before')
    @classmethod
    def validate_data(cls, data: bytes) -> bytes:
        if len(data) == 0:
            raise ValueError('Data cannot be empty')
        return data

    @field_validator('content_type', mode='before')
    @classmethod
    def validate_content_type(cls, content_type: str) -> str:
        if len(content_type) == 0:
            raise ValueError('Content type cannot be empty')
        return content_type

    @field_validator('data', mode='before')
    @classmethod
    def decode_base64_data(cls, value: object) -> bytes:
        if isinstance(value, str):
            try:
                return base64.b64decode(value, validate=True)
            except binascii.Error as exc:
                raise ValueError('Attachment data must be valid base64') from exc
        if isinstance(value, bytes):
            return value
        raise TypeError('Attachment data must be a base64 string or bytes')


class ImageAttachment(Attachment):
    r"""Image attachment model.

    Allowed content types:
        - image/png
        - image/jpeg
        - image/jpg
        - image/webp
    """

    ALLOWED_CONTENT_TYPES: ClassVar[frozenset[str]] = frozenset(
        {
            'image/png',
            'image/jpeg',
            'image/jpg',
            'image/webp',
        },
    )

    kind: Literal[AttachmentKind.IMAGE] = AttachmentKind.IMAGE

    @field_validator('content_type')
    @classmethod
    def validate_content_type(cls, content_type: str) -> str:
        normalized = content_type.lower()
        if normalized not in cls.ALLOWED_CONTENT_TYPES:
            allowed = ', '.join(sorted(cls.ALLOWED_CONTENT_TYPES))
            raise ValueError(
                f'Unsupported image content type: {content_type}. '
                f'Allowed types: {allowed}',
            )
        return normalized


class AudioAttachment(Attachment):
    r"""Audio attachment model.

    Allowed content types:
        - audio/mpeg
        - audio/mp3
        - audio/wav
        - audio/x-wav
        - audio/mp4
        - audio/x-m4a
        - audio/webm
    """

    ALLOWED_CONTENT_TYPES: ClassVar[frozenset[str]] = frozenset(
        {
            'audio/mpeg',
            'audio/mp3',
            'audio/wav',
            'audio/x-wav',
            'audio/mp4',
            'audio/x-m4a',
            'audio/webm',
        },
    )

    kind: Literal[AttachmentKind.AUDIO] = AttachmentKind.AUDIO

    @field_validator('content_type')
    @classmethod
    def validate_content_type(cls, content_type: str) -> str:
        normalized = content_type.lower()
        if normalized not in cls.ALLOWED_CONTENT_TYPES:
            allowed = ', '.join(sorted(cls.ALLOWED_CONTENT_TYPES))
            raise ValueError(
                f'Unsupported audio content type: {content_type}. '
                f'Allowed types: {allowed}',
            )
        return normalized


class CsvAttachment(Attachment):
    r"""CSV attachment model.

    Allowed content types:
        - text/csv
        - application/csv
        - text/plain
    """

    ALLOWED_CONTENT_TYPES: ClassVar[frozenset[str]] = frozenset(
        {
            'text/csv',
            'application/csv',
            'text/plain',
        },
    )

    kind: Literal[AttachmentKind.CSV] = AttachmentKind.CSV

    @field_validator('content_type')
    @classmethod
    def validate_content_type(cls, content_type: str) -> str:
        normalized = content_type.lower()
        if normalized not in cls.ALLOWED_CONTENT_TYPES:
            allowed = ', '.join(sorted(cls.ALLOWED_CONTENT_TYPES))
            raise ValueError(
                f'Unsupported CSV content type: {content_type}. '
                f'Allowed types: {allowed}',
            )
        return normalized

    @field_validator('data')
    @classmethod
    def validate_csv_content(cls, data: bytes) -> bytes:
        try:
            data.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise ValueError('CSV attachment must be valid UTF-8 text') from exc
        return data


AttachmentUnion = Annotated[
    Union[ImageAttachment, AudioAttachment, CsvAttachment],
    Field(discriminator='kind'),
]
