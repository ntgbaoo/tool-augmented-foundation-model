from abc import ABC
from enum import Enum
from typing import Annotated, ClassVar, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AttachmentKind(str, Enum):
    IMAGE = 'image'
    AUDIO = 'audio'
    CSV = 'csv'


class Attachment(BaseModel, ABC):
    filename: str = Field(..., min_length=1, max_length=255)
    content_type: str = Field(..., min_length=1)
    data: bytes = Field(..., min_length=1)
    kind: AttachmentKind

    model_config = ConfigDict(extra='forbid')

    @property
    def size_bytes(self) -> int:
        return len(self.data)


class ImageAttachment(Attachment):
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
