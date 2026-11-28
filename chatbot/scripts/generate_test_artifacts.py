#!/usr/bin/env python3
"""Generate sample media artifacts for local API testing.

Creates a folder with:
  - test-speech.wav   (audio for audio_to_text)
  - test-image.png    (image for image_segmentation)
  - test-data.csv     (csv for preview_csv_media / tabular prompts)
  - test-graph.csv    (directed org/social edge list for NetworkX tools)
  - postman_payload.json (base64-encoded /prompt body)

Usage:
    uv run --project chatbot python chatbot/scripts/generate_test_artifacts.py
    uv run --project chatbot python chatbot/scripts/generate_test_artifacts.py --output artifacts/test-media
    uv run --project chatbot python chatbot/scripts/generate_test_artifacts.py --prompt "Transcribe the audio and describe the image"
    uv run --project chatbot python chatbot/scripts/generate_test_artifacts.py --prompt "Build a graph from the edge-list CSV and rank nodes by importance"
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import math
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / 'artifacts' / 'test-media'
DEFAULT_PROMPT = (
    'Transcribe the attached audio. If an image is attached, describe it as well.'
)

TINY_PNG = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ'
    'AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='
)

SAMPLE_CSV = 'name,value\nhello,world\n'

# Edge-list headers for build_graph_from_csv (column names must match tool args).
GRAPH_CSV_COLUMNS = ('source', 'target', 'relation')

# Directed org + social graph for NetworkX tools: hubs (PageRank), a bridge
# (betweenness), intra-team triangles (triadic_census / clustering), and a
# review cycle (strongly connected component).
_ENGINEERING = ('Alice', 'Bob', 'Carol', 'Dave', 'Eve', 'Quinn', 'Wendy')
_PRODUCT = ('Frank', 'Grace', 'Heidi', 'Ruth', 'Victor')
_RESEARCH = ('Ivan', 'Judy', 'Karl', 'Tina', 'Xavier')
_OPS = ('Pat', 'Sam', 'Uma')
_TEAM_LEADS = {
    'Alice': 'Nia',
    'Frank': 'Olivia',
    'Ivan': 'Nia',
    'Pat': 'Mallory',
}


def write_png(path: Path) -> None:
    path.write_bytes(TINY_PNG)


def write_csv(path: Path) -> None:
    path.write_text(SAMPLE_CSV, encoding='utf-8')


def _add_edge(
    edges: list[tuple[str, str, str]],
    seen: set[tuple[str, str]],
    source: str,
    target: str,
    relation: str,
) -> None:
    r"""Append one directed edge if the ``(source, target)`` pair is new.

    Args:
        edges (list[tuple[str, str, str]]): Accumulator of ``(source, target, relation)``.
        seen (set[tuple[str, str]]): Directed pairs already added.
        source (str): Edge source node label.
        target (str): Edge destination node label.
        relation (str): Relation name written in the CSV.

    Raises:
        ValueError: If ``(source, target)`` was already added. A ``DiGraph`` would
            drop a second relation on the same pair.
    """
    pair = (source, target)
    if pair in seen:
        raise ValueError(
            f'Duplicate directed pair {source!r} -> {target!r}; '
            'GraphModality builds a DiGraph, so a second relation would be dropped.'
        )
    seen.add(pair)
    edges.append((source, target, relation))


def _add_bidirectional(
    edges: list[tuple[str, str, str]],
    seen: set[tuple[str, str]],
    pairs: tuple[tuple[str, str], ...],
    relation: str,
) -> None:
    for source, target in pairs:
        _add_edge(edges, seen, source, target, relation)
        _add_edge(edges, seen, target, source, relation)


def build_sample_graph_edges() -> list[tuple[str, str, str]]:
    r"""Build a directed edge list large enough to exercise NetworkX metrics.

    Each ``(source, target)`` appears once. ``GraphModality.networkx_graph`` is a
    ``DiGraph``, so a second relation on the same pair would overwrite the first.

    Returns:
        list[tuple[str, str, str]]: Unique ``(source, target, relation)`` rows.
    """
    edges: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    for team, lead in (
        (_ENGINEERING, 'Alice'),
        (_PRODUCT, 'Frank'),
        (_RESEARCH, 'Ivan'),
        (_OPS, 'Pat'),
    ):
        for member in team:
            if member != lead:
                _add_edge(edges, seen, member, lead, 'reports_to')
    for lead, manager in _TEAM_LEADS.items():
        _add_edge(edges, seen, lead, manager, 'reports_to')
    _add_edge(edges, seen, 'Nia', 'Mallory', 'reports_to')
    _add_edge(edges, seen, 'Olivia', 'Mallory', 'reports_to')

    # Peers only: member -> lead is already reports_to, so a reverse collab
    # edge would be dropped by DiGraph.
    _add_bidirectional(
        edges,
        seen,
        (
            ('Bob', 'Carol'),
            ('Dave', 'Eve'),
            ('Eve', 'Quinn'),
            ('Quinn', 'Dave'),
            ('Bob', 'Dave'),
            ('Wendy', 'Eve'),
        ),
        'collaborates_with',
    )
    _add_bidirectional(
        edges,
        seen,
        (
            ('Grace', 'Heidi'),
            ('Ruth', 'Victor'),
            ('Victor', 'Grace'),
        ),
        'collaborates_with',
    )
    _add_bidirectional(
        edges,
        seen,
        (
            ('Judy', 'Karl'),
            ('Tina', 'Xavier'),
            ('Xavier', 'Judy'),
        ),
        'collaborates_with',
    )
    _add_bidirectional(
        edges,
        seen,
        (('Sam', 'Uma'),),
        'collaborates_with',
    )
    for source, target in (
        ('Alice', 'Bob'),
        ('Alice', 'Carol'),
        ('Frank', 'Grace'),
        ('Frank', 'Heidi'),
        ('Ivan', 'Judy'),
        ('Ivan', 'Karl'),
        ('Pat', 'Sam'),
    ):
        _add_edge(edges, seen, source, target, 'collaborates_with')

    _add_bidirectional(
        edges,
        seen,
        (
            ('Alice', 'Frank'),
            ('Pat', 'Alice'),
        ),
        'knows',
    )
    # Manager -> lead only; the reverse is already reports_to.
    _add_edge(edges, seen, 'Nia', 'Ivan', 'knows')
    _add_edge(edges, seen, 'Olivia', 'Frank', 'knows')
    for source, target in (
        ('Carol', 'Grace'),
        ('Dave', 'Karl'),
        ('Eve', 'Tina'),
        ('Quinn', 'Ruth'),
        ('Wendy', 'Sam'),
        ('Heidi', 'Judy'),
        ('Victor', 'Xavier'),
        ('Uma', 'Olivia'),
    ):
        _add_edge(edges, seen, source, target, 'knows')

    # Wendy is the Engineering/Ops bridge (betweenness). Mallory is the
    # follows-hub (PageRank). Skip pairs already used by reports_to.
    for follower in (
        'Alice',
        'Frank',
        'Ivan',
        'Bob',
        'Grace',
        'Judy',
        'Sam',
        'Wendy',
        'Victor',
    ):
        _add_edge(edges, seen, follower, 'Mallory', 'follows')
    for follower in ('Bob', 'Carol', 'Dave', 'Quinn', 'Wendy'):
        _add_edge(edges, seen, follower, 'Nia', 'follows')

    for mentor, mentee in (
        ('Alice', 'Wendy'),
        ('Ivan', 'Tina'),
        ('Frank', 'Ruth'),
        ('Nia', 'Alice'),
        ('Olivia', 'Heidi'),
        ('Pat', 'Uma'),
    ):
        _add_edge(edges, seen, mentor, mentee, 'mentors')

    # Directed review cycles on pairs not used by collaborates_with.
    for source, target in (
        ('Bob', 'Quinn'),
        ('Quinn', 'Wendy'),
        ('Wendy', 'Bob'),
        ('Carol', 'Dave'),
        ('Dave', 'Wendy'),
        ('Wendy', 'Carol'),
        ('Alice', 'Eve'),
        ('Eve', 'Bob'),
    ):
        _add_edge(edges, seen, source, target, 'reviews')

    return edges


def write_graph_csv(path: Path) -> tuple[int, int, int]:
    r"""Write the sample org/social graph as a ``source,target,relation`` CSV.

    Args:
        path (Path): Destination file.

    Returns:
        tuple[int, int, int]: Unique node count, edge count, and relation-type count.
    """
    edges = build_sample_graph_edges()
    nodes = {node for source, target, _ in edges for node in (source, target)}
    relations = {relation for _, _, relation in edges}
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(GRAPH_CSV_COLUMNS)
    writer.writerows(edges)
    path.write_text(buffer.getvalue(), encoding='utf-8')
    return len(nodes), len(edges), len(relations)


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
    encode_script = REPO_ROOT / 'chatbot' / 'scripts' / 'encode_media.py'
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
    node_count, edge_count, relation_count = write_graph_csv(graph_csv_path)
    audio_source = write_speech_wav(wav_path)
    payload_path = write_postman_payload(output_dir, args.prompt)

    print(f'Generated artifacts in {output_dir}')
    print(f'  - {png_path.name} ({png_path.stat().st_size} bytes)')
    print(f'  - {csv_path.name} ({csv_path.stat().st_size} bytes)')
    print(
        f'  - {graph_csv_path.name} ({graph_csv_path.stat().st_size} bytes) '
        f'[{node_count} nodes, {edge_count} edges, {relation_count} relations]'
    )
    print(f'  - {wav_path.name} ({wav_path.stat().st_size} bytes) [{audio_source}]')
    print(f'  - {payload_path.name}')
    print()
    print('Graph CSV columns: source, target, relation')
    print(
        'Structure: 4 teams + exec, reports_to hierarchy, collaborates_with '
        'triangles, follows-hub Mallory, Wendy as Engineering/Ops bridge, '
        'Engineering reviews cycle.'
    )
    print('Example prompt (media order matches sorted filenames in payload):')
    print(
        '  Preview the graph CSV, build a runtime graph from it using columns '
        'source, target, relation, then search for a NetworkX function that '
        'ranks nodes by importance and run it on the graph. Also report '
        'betweenness and whether the graph has directed triangles.'
    )
    print()
    print('Next steps:')
    print('  1. make infra && make chatbot')
    print(f'  2. POST /prompt with body from {payload_path}')
    print(
        '  3. Or encode one file: uv run --project chatbot python chatbot/scripts/encode_audio.py',
        wav_path,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
