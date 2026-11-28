#!/usr/bin/env python3
"""Encode a single audio file as base64 for testing POST /prompt.

Usage:
    uv run --project chatbot python chatbot/scripts/encode_audio.py /path/to/audio.wav
    uv run --project chatbot python chatbot/scripts/encode_audio.py /path/to/audio.mp3 --json
    uv run --project chatbot python chatbot/scripts/encode_audio.py /path/to/audio.wav --output audio.b64.txt
    uv run --project chatbot python chatbot/scripts/encode_audio.py /path/to/audio.wav --json --prompt "Transcribe this audio"
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
from pathlib import Path

EXTENSION_TO_CONTENT_TYPE: dict[str, str] = {
    '.mp3': 'audio/mpeg',
    '.mpeg': 'audio/mpeg',
    '.wav': 'audio/wav',
    '.m4a': 'audio/x-m4a',
    '.webm': 'audio/webm',
    '.mp4': 'audio/mp4',
}


def infer_content_type(path: Path) -> str:
    content_type = EXTENSION_TO_CONTENT_TYPE.get(path.suffix.lower())
    if content_type is not None:
        return content_type
    guessed_type, _ = mimetypes.guess_type(path.name)
    if guessed_type and guessed_type.startswith('audio/'):
        return guessed_type
    supported = ', '.join(sorted(EXTENSION_TO_CONTENT_TYPE))
    raise ValueError(
        f'Unsupported audio type for {path.name}. Supported extensions: {supported}',
    )


def encode_audio(path: Path) -> tuple[str, str]:
    content_type = infer_content_type(path)
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    return content_type, encoded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Encode one audio file as base64 for API testing.',
    )
    parser.add_argument(
        'audio_file',
        type=Path,
        help='Path to an audio file (wav, mp3, m4a, webm, mp4)',
    )
    parser.add_argument(
        '--output',
        type=Path,
        help='Write base64 string to this file instead of stdout',
    )
    parser.add_argument(
        '--json',
        action='store_true',
        help='Print a /prompt-ready JSON object with kind, content_type, and data',
    )
    parser.add_argument(
        '--prompt',
        default='Transcribe the attached audio.',
        help='Prompt text when using --json (default: transcribe prompt)',
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audio_path = args.audio_file.expanduser().resolve()

    if not audio_path.is_file():
        print(f'Error: file not found: {audio_path}', file=sys.stderr)
        return 1

    try:
        content_type, encoded = encode_audio(audio_path)
    except ValueError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1

    if args.json:
        payload = {
            'prompt': args.prompt,
            'media': [
                {
                    'kind': 'audio',
                    'content_type': content_type,
                    'data': encoded,
                },
            ],
        }
        output = json.dumps(payload, indent=2)
    else:
        output = encoded

    if args.output:
        args.output.write_text(output, encoding='utf-8')
        print(f'Wrote {len(output)} chars to {args.output.resolve()}')
    else:
        print(output)

    print(
        f'# source={audio_path.name} content_type={content_type} '
        f'base64_chars={len(encoded)}',
        file=sys.stderr,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
