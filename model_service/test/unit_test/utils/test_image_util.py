from io import BytesIO

import pytest
from PIL import Image

from model_service.src.exception.base import AppError
from model_service.src.utils.image_util import decode_image


def test_decode_image_returns_rgb_image() -> None:
    buffer = BytesIO()
    Image.new('RGB', (2, 2), 'red').save(buffer, format='PNG')

    image = decode_image(buffer.getvalue())

    assert image.mode == 'RGB'
    assert image.size == (2, 2)


def test_decode_image_rejects_unreadable_bytes() -> None:
    with pytest.raises(AppError, match='Could not decode image'):
        decode_image(b'not-an-image')
