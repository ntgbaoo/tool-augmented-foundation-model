import base64
import binascii
from abc import ABC
from enum import Enum
from typing import Annotated, ClassVar, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MediaKind(str, Enum):
    IMAGE = 'image'
    AUDIO = 'audio'
    CSV = 'csv'


class Media(BaseModel, ABC):
    r"""Media model.

    Attributes:
        content_type: The content type of the media.
        data: The data of the media - base64 encoded.
        kind: The kind of the media.
    """

    content_type: str = Field(
        ...,
        description='The content type of the media',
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
        description='The data of the media - base64 encoded',
        min_length=1,
    )
    kind: MediaKind = Field(
        ...,
        description='The kind of the media',
        examples=[
            MediaKind.IMAGE,
            MediaKind.AUDIO,
            MediaKind.CSV,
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
                raise ValueError('Media data must be valid base64') from exc
        if isinstance(value, bytes):
            return value
        raise TypeError('Media data must be a base64 string or bytes')


class ImageMedia(Media):
    r"""Image media model.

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

    kind: Literal[MediaKind.IMAGE] = MediaKind.IMAGE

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


class AudioMedia(Media):
    r"""Audio media model.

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

    kind: Literal[MediaKind.AUDIO] = MediaKind.AUDIO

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


class CsvMedia(Media):
    r"""CSV media model.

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

    kind: Literal[MediaKind.CSV] = MediaKind.CSV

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
            raise ValueError('CSV media must be valid UTF-8 text') from exc
        return data


MediaUnion = Annotated[
    Union[ImageMedia, AudioMedia, CsvMedia],
    Field(discriminator='kind'),
]
