from io import BytesIO

from PIL import Image, UnidentifiedImageError

from model_service.src.exception.base import AppError


def decode_image(image_bytes: bytes) -> Image.Image:
    r"""Load image bytes as an RGB PIL image.

    Args:
        image_bytes: Encoded image bytes.

    Returns:
        PIL.Image.Image: Image in RGB mode.

    Raises:
        AppError: If ``image_bytes`` is not a readable image.
    """
    try:
        return Image.open(BytesIO(image_bytes)).convert('RGB')
    except (UnidentifiedImageError, OSError) as exc:
        raise AppError(
            f'Could not decode image: {exc}',
            user_error_message='The image could not be read.',
        ) from exc
