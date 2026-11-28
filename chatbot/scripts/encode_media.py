#!/usr/bin/env python3
"""Encode media files as base64 and write a Postman-ready /prompt JSON payload.

Usage:
    uv run --project chatbot python chatbot/scripts/encode_media.py /path/to/photo.jpg
    uv run --project chatbot python chatbot/scripts/encode_media.py /path/to/media_folder
    uv run --project chatbot python chatbot/scripts/encode_media.py /path/to/media --prompt "Describe this"
    uv run --project chatbot python chatbot/scripts/encode_media.py /path/to/photo.jpg --output my_payload.json

For a directory, reads every file in the folder (non-recursive, skips hidden files
and the output file). For a single file, encodes that file only. Writes a JSON body
you can paste into Postman for POST /prompt.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
from pathlib import Path

DEFAULT_OUTPUT = 'postman_payload.json'
DEFAULT_PROMPT = 'Analyze the attached files.'

EXTENSION_TO_KIND: dict[str, str] = {
    '.png': 'image',
    '.jpg': 'image',
    '.jpeg': 'image',
    '.webp': 'image',
    '.mp3': 'audio',
    '.mpeg': 'audio',
    '.wav': 'audio',
    '.m4a': 'audio',
    '.webm': 'audio',
    '.mp4': 'audio',
    '.csv': 'csv',
    '.txt': 'csv',
}

SUPPORTED_MEDIA_EXTENSIONS: frozenset[str] = frozenset(EXTENSION_TO_KIND)

EXTENSION_TO_CONTENT_TYPE: dict[str, str] = {
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.mp3': 'audio/mpeg',
    '.mpeg': 'audio/mpeg',
    '.wav': 'audio/wav',
    '.m4a': 'audio/x-m4a',
    '.webm': 'audio/webm',
    '.mp4': 'audio/mp4',
    '.csv': 'text/csv',
    '.txt': 'text/plain',
}


def infer_media_meta(path: Path) -> tuple[str, str]:
    extension = path.suffix.lower()
    kind = EXTENSION_TO_KIND.get(extension)
    if kind is None:
        guessed_type, _ = mimetypes.guess_type(path.name)
        if guessed_type:
            if guessed_type.startswith('image/'):
                kind = 'image'
            elif guessed_type.startswith('audio/'):
                kind = 'audio'
            elif guessed_type in {'text/csv', 'application/csv', 'text/plain'}:
                kind = 'csv'
        if kind is None:
            supported = ', '.join(sorted(EXTENSION_TO_KIND))
            raise ValueError(
                f'Unsupported file type for {path.name}. '
                f'Supported extensions: {supported}',
            )

    content_type = EXTENSION_TO_CONTENT_TYPE.get(extension)
    if content_type is None:
        guessed_type, _ = mimetypes.guess_type(path.name)
        content_type = guessed_type or 'application/octet-stream'

    return kind, content_type


def encode_file(path: Path) -> dict[str, str]:
    kind, content_type = infer_media_meta(path)
    raw = path.read_bytes()
    if kind == 'csv':
        raw.decode('utf-8')

    return {
        'kind': kind,
        'content_type': content_type,
        'data': base64.b64encode(raw).decode('ascii'),
    }


def collect_files(folder: Path, output_path: Path) -> list[Path]:
    files = [
        path
        for path in sorted(folder.iterdir())
        if path.is_file()
        and not path.name.startswith('.')
        and path.suffix.lower() in SUPPORTED_MEDIA_EXTENSIONS
        and path.resolve() != output_path.resolve()
    ]
    if not files:
        supported = ', '.join(sorted(SUPPORTED_MEDIA_EXTENSIONS))
        raise ValueError(
            f'No encodable media files found in {folder}. '
            f'Supported extensions: {supported}',
        )
    return files


def resolve_media_paths(media_path: Path, output_path: Path) -> list[Path]:
    if media_path.is_file():
        if media_path.resolve() == output_path.resolve():
            raise ValueError('Output file cannot be the same as the input file')
        return [media_path]
    if media_path.is_dir():
        return collect_files(media_path, output_path)
    raise ValueError(f'Not a file or directory: {media_path}')


def build_payload(paths: list[Path], prompt: str) -> dict[str, object]:
    return {
        'prompt': prompt,
        'media': [encode_file(path) for path in paths],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Encode media file(s) to base64 for POST /prompt in Postman.',
    )
    parser.add_argument(
        'media_path',
        type=Path,
        help='Image, audio, or CSV file, or folder containing such files',
    )
    parser.add_argument(
        '--prompt',
        default=DEFAULT_PROMPT,
        help=f'Prompt text for the request body (default: {DEFAULT_PROMPT!r})',
    )
    parser.add_argument(
        '--output',
        default=DEFAULT_OUTPUT,
        help=(
            'Output JSON filename (written next to the input file, or inside the '
            f'folder when input is a directory; default: {DEFAULT_OUTPUT})'
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    media_path = args.media_path.expanduser().resolve()

    if not media_path.exists():
        print(f'Error: path does not exist: {media_path}', file=sys.stderr)
        return 1

    if media_path.is_file():
        output_dir = media_path.parent
    elif media_path.is_dir():
        output_dir = media_path
    else:
        print(f'Error: not a file or directory: {media_path}', file=sys.stderr)
        return 1

    output_path = (output_dir / args.output).resolve()

    try:
        paths = resolve_media_paths(media_path, output_path)
        payload = build_payload(paths, args.prompt)
    except ValueError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1

    output_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'Wrote {len(payload["media"])} media item(s) to {output_path}')
    for path, item in zip(paths, payload['media'], strict=True):
        data_len = len(item['data'])
        print(
            f'  - {path.name} kind={item["kind"]} '
            f'content_type={item["content_type"]} '
            f'base64_chars={data_len}',
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
