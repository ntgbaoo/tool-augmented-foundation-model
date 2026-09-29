#!/usr/bin/env python3
"""Generate sample media artifacts for local API testing.

Creates a folder with:
  - test-speech.wav   (audio for audio_to_text)
  - test-image.png    (image for image_segmentation)
  - test-data.csv     (csv for preview_csv_media / tabular prompts)
  - test-graph.csv    (edge-list csv for build_graph_from_csv)
  - postman_payload.json (base64-encoded /prompt body)

Usage:
    uv run python scripts/generate_test_artifacts.py
    uv run python scripts/generate_test_artifacts.py --output artifacts/test-media
    uv run python scripts/generate_test_artifacts.py --prompt "Transcribe the audio and describe the image"
"""

from __future__ import annotations

import argparse
import base64
import math
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / 'artifacts' / 'test-media'
DEFAULT_PROMPT = (
    'Transcribe the attached audio. If an image is attached, describe it as well.'
)

TINY_PNG = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ'
    'AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='
)

SAMPLE_CSV = 'name,value\nhello,world\n'

# Edge list for build_graph_from_csv (columns must match tool args exactly).
SAMPLE_GRAPH_CSV = (
    'source,target,relation\n'
    'Alice,Bob,knows\n'
    'Bob,Carol,knows\n'
    'Carol,Dave,works_with\n'
    'Alice,Dave,met_at\n'
)


def write_png(path: Path) -> None:
    path.write_bytes(TINY_PNG)


def write_csv(path: Path) -> None:
    path.write_text(SAMPLE_CSV, encoding='utf-8')


def write_graph_csv(path: Path) -> None:
    path.write_text(SAMPLE_GRAPH_CSV, encoding='utf-8')


def write_tone_wav(
    path: Path, duration_sec: float = 2.0, sample_rate: int = 16000
) -> None:
    """Write a mono 16-bit WAV with a 440 Hz tone (fallback when say is unavailable)."""
    frame_count = int(sample_rate * duration_sec)
    with wave.open(str(path), 'w') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        frames = b''.join(
            struct.pack(
                '<h',
                int(32767 * 0.3 * math.sin(2 * math.pi * 440 * i / sample_rate)),
            )
            for i in range(frame_count)
        )
        wav_file.writeframes(frames)


def write_speech_wav(path: Path) -> str:
    """Prefer macOS say + afconvert; fall back to synthetic tone WAV."""
    say = shutil.which('say')
    afconvert = shutil.which('afconvert')
    if say and afconvert:
        aiff_path = path.with_suffix('.aiff')
        subprocess.run(
            [
                say,
                '-o',
                str(aiff_path),
                'Hello, please introduce yourself and tell me what you can do.',
            ],
            check=True,
        )
        subprocess.run(
            [afconvert, str(aiff_path), str(path), '-d', 'LEI16', '-f', 'WAVE'],
            check=True,
        )
        aiff_path.unlink(missing_ok=True)
        return 'macOS say + afconvert'

    write_tone_wav(path)
    return 'synthetic 440 Hz tone (install say/afconvert on macOS for real speech)'


def write_postman_payload(output_dir: Path, prompt: str) -> Path:
    encode_script = REPO_ROOT / 'scripts' / 'encode_media.py'
    payload_path = output_dir / 'postman_payload.json'
    subprocess.run(
        [
            sys.executable,
            str(encode_script),
            str(output_dir),
            '--prompt',
            prompt,
            '--output',
            payload_path.name,
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    return payload_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate sample media artifacts for POST /prompt testing.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f'Output directory (default: {DEFAULT_OUTPUT.relative_to(REPO_ROOT)})',
    )
    parser.add_argument(
        '--prompt',
        default=DEFAULT_PROMPT,
        help='Prompt text embedded in postman_payload.json',
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    png_path = output_dir / 'test-image.png'
    csv_path = output_dir / 'test-data.csv'
    graph_csv_path = output_dir / 'test-graph.csv'
    wav_path = output_dir / 'test-speech.wav'

    write_png(png_path)
    write_csv(csv_path)
    write_graph_csv(graph_csv_path)
    audio_source = write_speech_wav(wav_path)
    payload_path = write_postman_payload(output_dir, args.prompt)

    print(f'Generated artifacts in {output_dir}')
    print(f'  - {png_path.name} ({png_path.stat().st_size} bytes)')
    print(f'  - {csv_path.name} ({csv_path.stat().st_size} bytes)')
    print(f'  - {graph_csv_path.name} ({graph_csv_path.stat().st_size} bytes)')
    print(f'  - {wav_path.name} ({wav_path.stat().st_size} bytes) [{audio_source}]')
    print(f'  - {payload_path.name}')
    print()
    print('Graph CSV columns: source, target, relation')
    print('Example prompt (media order matches sorted filenames in payload):')
    print(
        '  Preview the graph CSV, build a runtime graph from it using columns '
        'source, target, relation, then summarize node count.'
    )
    print()
    print('Next steps:')
    print('  1. make infra && make server && make worker')
    print(f'  2. POST /prompt with body from {payload_path}')
    print('  3. Or encode one file: uv run python scripts/encode_audio.py', wav_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
