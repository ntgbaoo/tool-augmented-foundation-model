import base64

import pytest
from server.src.dto.request.attachment import (
    AttachmentKind,
    CsvAttachment,
    ImageAttachment,
)


def test_image_attachment_accepts_allowed_content_type() -> None:
    attachment = ImageAttachment(
        content_type='image/png',
        data=b'png-bytes',
    )

    assert attachment.kind == AttachmentKind.IMAGE
    assert attachment.content_type == 'image/png'


def test_image_attachment_rejects_invalid_content_type() -> None:
    with pytest.raises(ValueError, match='Unsupported image content type'):
        ImageAttachment(
            content_type='image/gif',
            data=b'gif-bytes',
        )


def test_image_attachment_decodes_base64_string() -> None:
    raw = b'\x89PNG\r\n'
    attachment = ImageAttachment(
        content_type='image/png',
        data=base64.b64encode(raw).decode(),
    )

    assert attachment.data == raw


def test_image_attachment_rejects_invalid_base64() -> None:
    with pytest.raises(ValueError, match='Attachment data must be valid base64'):
        ImageAttachment(
            content_type='image/png',
            data='not-valid-base64!!!',
        )


def test_csv_attachment_requires_utf8_bytes() -> None:
    attachment = CsvAttachment(
        content_type='text/csv',
        data=b'name,value\na,1',
    )

    assert attachment.data.decode('utf-8') == 'name,value\na,1'


def test_csv_attachment_rejects_non_utf8_bytes() -> None:
    with pytest.raises(ValueError, match='CSV attachment must be valid UTF-8 text'):
        CsvAttachment(
            content_type='text/csv',
            data=b'\xff\xfe',
        )
