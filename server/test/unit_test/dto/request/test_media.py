import base64

import pytest
from server.src.dto.request.media import (
    CsvMedia,
    ImageMedia,
    MediaKind,
)


def test_image_media_accepts_allowed_content_type() -> None:
    media = ImageMedia(
        content_type='image/png',
        data=b'png-bytes',
    )

    assert media.kind == MediaKind.IMAGE
    assert media.content_type == 'image/png'


def test_image_media_rejects_invalid_content_type() -> None:
    with pytest.raises(ValueError, match='Unsupported image content type'):
        ImageMedia(
            content_type='image/gif',
            data=b'gif-bytes',
        )


def test_image_media_decodes_base64_string() -> None:
    raw = b'\x89PNG\r\n'
    media = ImageMedia(
        content_type='image/png',
        data=base64.b64encode(raw).decode(),
    )

    assert media.data == raw


def test_image_media_rejects_invalid_base64() -> None:
    with pytest.raises(ValueError, match='Media data must be valid base64'):
        ImageMedia(
            content_type='image/png',
            data='not-valid-base64!!!',
        )


def test_csv_media_requires_utf8_bytes() -> None:
    media = CsvMedia(
        content_type='text/csv',
        data=b'name,value\na,1',
    )

    assert media.data.decode('utf-8') == 'name,value\na,1'


def test_csv_media_rejects_non_utf8_bytes() -> None:
    with pytest.raises(ValueError, match='CSV media must be valid UTF-8 text'):
        CsvMedia(
            content_type='text/csv',
            data=b'\xff\xfe',
        )


def test_image_media_exposes_size_bytes() -> None:
    media = ImageMedia(content_type='image/png', data=b'png-bytes')

    assert media.size_bytes == len(b'png-bytes')


def test_image_media_rejects_empty_data() -> None:
    with pytest.raises(ValueError, match='Data cannot be empty'):
        ImageMedia(content_type='image/png', data=b'')


def test_image_media_rejects_invalid_data_type() -> None:
    with pytest.raises(TypeError, match='Media data must be a base64 string or bytes'):
        ImageMedia(content_type='image/png', data=123)  # type: ignore[arg-type]


def test_audio_media_accepts_allowed_content_type() -> None:
    from server.src.dto.request.media import AudioMedia

    media = AudioMedia(content_type='audio/mpeg', data=b'mp3-bytes')

    assert media.kind == MediaKind.AUDIO
    assert media.content_type == 'audio/mpeg'


def test_audio_media_rejects_invalid_content_type() -> None:
    from server.src.dto.request.media import AudioMedia

    with pytest.raises(ValueError, match='Unsupported audio content type'):
        AudioMedia(content_type='audio/ogg', data=b'ogg-bytes')


def test_csv_media_rejects_invalid_content_type() -> None:
    with pytest.raises(ValueError, match='Unsupported CSV content type'):
        CsvMedia(content_type='application/json', data=b'{}')
