#!/usr/bin/env python3
"""Smoke-test S3Client upload and presigned URL generation.

Requires in chatbot/.env (or environment):
    AWS_ACCESS_KEY_ID
    AWS_SECRET_ACCESS_KEY
    AWS_REGION
    S3_BUCKET_NAME

Usage:
    uv run --project chatbot python chatbot/scripts/tests/test_s3_upload.py
    uv run --project chatbot python chatbot/scripts/tests/test_s3_upload.py /path/to/image.png
    uv run --project chatbot python chatbot/scripts/tests/test_s3_upload.py /path/to/image.png --key smoke-tests/my-image.png
"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import os
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import boto3
from dotenv import load_dotenv

from chatbot.src.dto.request.media import ImageMedia
from chatbot.src.service.media_artifacts.s3 import S3Client

# Presigned URL lifetime for smoke test downloads
PRESIGNED_URL_EXPIRES_IN = 5 * 60  # 5 minutes
TINY_PNG_B64 = (
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ'
    'AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='
)


def _load_image(image_path: Path | None) -> tuple[bytes, str]:
    if image_path is None:
        return base64.b64decode(TINY_PNG_B64), 'image/png'

    if not image_path.is_file():
        raise FileNotFoundError(f'Image not found: {image_path}')

    content_type = (
        mimetypes.guess_type(image_path.name)[0] or 'application/octet-stream'
    )
    if content_type not in ImageMedia.ALLOWED_CONTENT_TYPES:
        allowed = ', '.join(sorted(ImageMedia.ALLOWED_CONTENT_TYPES))
        raise ValueError(
            f'Unsupported content type {content_type!r}. Allowed: {allowed}',
        )

    return image_path.read_bytes(), content_type


def _require_env(name: str) -> str:
    value = os.getenv(name, '').strip()
    if not value:
        raise SystemExit(f'Missing required environment variable: {name}')
    return value


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Test S3Client upload and presigned URL.'
    )
    parser.add_argument(
        'image',
        nargs='?',
        type=Path,
        help='Optional image file to upload (defaults to built-in 1x1 PNG)',
    )
    parser.add_argument(
        '--key',
        help='S3 object key (default: smoke-tests/<uuid>.png)',
    )
    parser.add_argument(
        '--expires-in',
        type=int,
        default=PRESIGNED_URL_EXPIRES_IN,
        help='Presigned URL expiry in seconds (default: 300 / 5 minutes)',
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / 'chatbot' / '.env', override=True)
    bucket_name = _require_env('S3_BUCKET_NAME')
    region_name = _require_env('AWS_REGION')

    image_bytes, content_type = _load_image(args.image)
    extension = mimetypes.guess_extension(content_type) or '.png'
    key = args.key or f'smoke-tests/{uuid.uuid4()}{extension}'

    media = ImageMedia(content_type=content_type, data=image_bytes)
    client = S3Client(bucket_name=bucket_name, region_name=region_name)

    print(f'Uploading to s3://{bucket_name}/{key} ({len(image_bytes)} bytes)...')
    client.upload_media_artifact(media, key)

    boto3.client('s3', region_name=region_name).head_object(
        Bucket=bucket_name,
        Key=key,
    )
    print('Upload verified (head_object OK).')

    presigned_url = client.presigned_get_url(key, expires_in=args.expires_in)
    print(f'Presigned GET URL (expires in {args.expires_in}s):\n{presigned_url}')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(1) from exc
