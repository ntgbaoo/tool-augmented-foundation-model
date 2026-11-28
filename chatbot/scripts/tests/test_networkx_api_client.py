#!/usr/bin/env python3
"""Write raw get_networkX_function_code_doc output for every supported function.

Usage:
    uv run --project chatbot python chatbot/scripts/tests/test_networkx_api_client.py
    uv run --project chatbot python chatbot/scripts/tests/test_networkx_api_client.py --output scripts/tests/output/networkx_api_client_report.txt
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent / 'output' / 'networkx_api_client_report.txt'
)


def build_report() -> str:
    from chatbot.src.service.graph.networkX_api_client import NetworkXAPIClient

    client = NetworkXAPIClient()
    parts: list[str] = []
    for func_name in client.support_networkX_functions:
        parts.append(client.get_networkX_function_code_doc(func_name))
    return '\n'.join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f'Report path (default: {DEFAULT_OUTPUT})',
    )
    args = parser.parse_args()

    try:
        report = build_report()
    except Exception:
        traceback.print_exc()
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding='utf-8')
    print(f'Wrote report to {args.output.resolve()}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
