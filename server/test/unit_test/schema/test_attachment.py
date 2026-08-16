import pytest
from server.src.schema.attachment import AttachmentKind, ImageAttachment


def test_image_attachment_accepts_allowed_content_type() -> None:
    attachment = ImageAttachment(
        filename='photo.png',
        content_type='image/png',
        data=b'png-bytes',
    )

    assert attachment.kind == AttachmentKind.IMAGE
    assert attachment.content_type == 'image/png'


def test_image_attachment_rejects_invalid_content_type() -> None:
    with pytest.raises(ValueError, match='Unsupported image content type'):
        ImageAttachment(
            filename='photo.gif',
            content_type='image/gif',
            data=b'gif-bytes',
        )
