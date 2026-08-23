#!/usr/bin/env python3
"""Encode attachment files as base64 and write a Postman-ready /prompt JSON payload.

Usage:
    uv run python scripts/encode_attachments.py /path/to/attachments
    uv run python scripts/encode_attachments.py /path/to/attachments --prompt "Describe this"
    uv run python scripts/encode_attachments.py /path/to/attachments --output my_payload.json

Reads every file in the folder (non-recursive, skips hidden files and the output file)
and writes a JSON body you can paste into Postman for POST /prompt.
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


def infer_attachment_meta(path: Path) -> tuple[str, str]:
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
    kind, content_type = infer_attachment_meta(path)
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
        and path.resolve() != output_path.resolve()
    ]
    if not files:
        raise ValueError(f'No files found in {folder}')
    return files


def build_payload(folder: Path, prompt: str, output_path: Path) -> dict[str, object]:
    attachments = [encode_file(path) for path in collect_files(folder, output_path)]
    return {
        'prompt': prompt,
        'attachments': attachments,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Encode folder attachments to base64 for POST /prompt in Postman.',
    )
    parser.add_argument(
        'folder',
        type=Path,
        help='Folder containing image, audio, or CSV attachment files',
    )
    parser.add_argument(
        '--prompt',
        default=DEFAULT_PROMPT,
        help=f'Prompt text for the request body (default: {DEFAULT_PROMPT!r})',
    )
    parser.add_argument(
        '--output',
        default=DEFAULT_OUTPUT,
        help=f'Output JSON filename written inside the folder (default: {DEFAULT_OUTPUT})',
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    folder = args.folder.expanduser().resolve()

    if not folder.is_dir():
        print(f'Error: not a directory: {folder}', file=sys.stderr)
        return 1

    output_path = (folder / args.output).resolve()

    try:
        payload = build_payload(folder, args.prompt, output_path)
    except ValueError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1

    output_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'Wrote {len(payload["attachments"])} attachment(s) to {output_path}')
    for attachment in payload['attachments']:
        data_len = len(attachment['data'])
        print(
            f'  - kind={attachment["kind"]} '
            f'content_type={attachment["content_type"]} '
            f'base64_chars={data_len}',
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
