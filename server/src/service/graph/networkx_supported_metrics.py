"""Discover public NetworkX graph metrics safe for LLM tool output.

Filters out APIs that return NetworkX graphs, NumPy arrays, or lack a Returns
docstring. Uses ``getattr(networkx, name)``, not ``_registered_algorithms``.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Iterator

EXCLUDED_FUNCTION_DOC_SECTIONS = frozenset({'Examples'})

import networkx as nx

ALLOWED_MODULE_PREFIXES: tuple[str, ...] = (
    'networkx.algorithms.',
    'networkx.classes.function',
)

DENY_MODULE_PREFIXES: tuple[str, ...] = (
    'networkx.algorithms.link_prediction',
    'networkx.algorithms.isomorphism',
    'networkx.algorithms.operators',
    'networkx.algorithms.minors',
    'networkx.algorithms.bipartite',
    'networkx.linalg.',
)

DENY_NAME_PREFIXES: tuple[str, ...] = (
    'read_',
    'write_',
    'draw_',
    'set_',
    'remove_',
    'add_',
)

DENY_NAME_EXACT: frozenset[str] = frozenset(
    {
        'subgraph',
        'induced_subgraph',
        'edge_subgraph',
        'restricted_view',
        'freeze',
        'create_empty_copy',
        'compose',
        'union',
        'disjoint_union',
        'cartesian_product',
        'lexicographical_product',
        'strong_product',
        'tensor_product',
        'power',
        'reverse',
        'to_directed',
        'to_undirected',
        'condensation',
        'transitive_closure',
        'transitive_reduction',
        'transitive_closure_dag',
        'minimum_spanning_tree',
        'bfs_tree',
        'dfs_tree',
        'google_matrix',
        'dag_to_branching',
    }
)

DENY_NAME_PREFIX_PATTERNS: tuple[str, ...] = (
    'all_pairs_',
    'all_simple_',
)

DENY_NAME_SUFFIXES: tuple[str, ...] = ('_tree', '_matrix', '_numpy')

DENY_MATRIX_MODULE_MARKERS: tuple[str, ...] = (
    'graphmatrix',
    'laplacianmatrix',
    'attrmatrix',
    'bethehessianmatrix',
    'modularitymatrix',
)

NUMPY_RETURN_RE = re.compile(
    r'ndarray|NumPy array|numpy\.|sparse matrix|scipy\.sparse',
    re.IGNORECASE,
)

GRAPH_RETURN_RE = re.compile(
    r"""
    NetworkX\s+(?:Multi)?(?:Di)?Graph
    | \b(?:Multi)?(?:Di)?Graph\s*:
    | \b(?:Multi)?(?:Di)?Graph\b
    | oriented\s+tree
    | residual\s+network
    | Returns?\s+(?:the\s+)?(?:a\s+)?graph
    | generator\s+of\s+(?:Di)?Graphs?
    | iterator\s+of\s+(?:Di)?Graphs?
    | \bDiGraphs?\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _is_matrix_builder(name: str, module: str) -> bool:
    if any(marker in module for marker in DENY_MATRIX_MODULE_MARKERS):
        return True
    return '_matrix' in name.lower()


def _name_denied(name: str) -> bool:
    if name in DENY_NAME_EXACT:
        return True
    if any(name.startswith(prefix) for prefix in DENY_NAME_PREFIXES):
        return True
    if any(name.startswith(prefix) for prefix in DENY_NAME_PREFIX_PATTERNS):
        return True
    return any(name.endswith(suffix) for suffix in DENY_NAME_SUFFIXES)


def _is_numpydoc_section_header(lines: list[str], index: int) -> bool:
    if index + 1 >= len(lines):
        return False
    title = lines[index].strip()
    if not title:
        return False
    underline = lines[index + 1].strip()
    if len(underline) < max(3, len(title)):
        return False
    return all(c == '-' for c in underline) or all(c == '_' for c in underline)


def strip_networkx_function_doc(doc: str) -> str:
    r"""Remove selected numpydoc sections from a NetworkX docstring.

    Args:
        doc (str): Full docstring text from ``inspect.getdoc``.

    Returns:
        str: Docstring with sections listed in ``EXCLUDED_FUNCTION_DOC_SECTIONS``
            removed, plus doctest lines (``>>>`` / ``...``).
    """
    if not doc:
        return ''
    lines = doc.splitlines()
    kept: list[str] = []
    index = 0
    while index < len(lines):
        title = lines[index].strip()
        if title in EXCLUDED_FUNCTION_DOC_SECTIONS and _is_numpydoc_section_header(
            lines, index
        ):
            index += 2
            while index < len(lines) and not _is_numpydoc_section_header(lines, index):
                index += 1
            continue
        kept.append(lines[index])
        index += 1
    text = '\n'.join(kept).strip()
    text = re.sub(r'\n(?:\s*(?:>>>|\.\.\.) .*\n?)+', '\n', text)
    return text.strip()


def extract_returns_section(doc: str) -> str:
    r"""Extract the numpydoc ``Returns`` section body from a docstring.

    Args:
        doc (str): Full docstring text.

    Returns:
        str: Text under ``Returns``, or empty string if the section is missing.
    """
    if not doc:
        return ''
    lines = doc.splitlines()
    index = 0
    while index < len(lines):
        if lines[index].strip() == 'Returns' and _is_numpydoc_section_header(
            lines, index
        ):
            index += 2
            body: list[str] = []
            while index < len(lines) and not _is_numpydoc_section_header(lines, index):
                body.append(lines[index])
                index += 1
            return '\n'.join(body).strip()
        index += 1
    return ''


def _returns_graph_or_matrix(returns: str) -> bool:
    return bool(NUMPY_RETURN_RE.search(returns) or GRAPH_RETURN_RE.search(returns))


def resolve_supported_networkx_metric(
    name: str,
) -> Callable[..., object] | None:
    r"""Resolve a public NetworkX function if it passes LLM tool allowlist rules.

    Checks module prefix, denied names, first parameter ``G``, and numpydoc
    ``Returns`` (must exist and must not describe a graph or NumPy array return).

    Args:
        name (str): Attribute name on the top-level ``networkx`` module.

    Returns:
        Callable[..., object] | None: The function, or ``None`` if rejected.
    """
    entry = getattr(nx, name, None)
    if inspect.isclass(entry):
        return None
    if not callable(entry):
        return None

    module = getattr(entry, '__module__', '') or ''
    if not any(module.startswith(prefix) for prefix in ALLOWED_MODULE_PREFIXES):
        return None
    if any(module.startswith(prefix) for prefix in DENY_MODULE_PREFIXES):
        return None
    if _name_denied(name):
        return None
    if _is_matrix_builder(name, module):
        return None

    try:
        params = list(inspect.signature(entry).parameters.values())
    except (TypeError, ValueError):
        return None
    if not params or params[0].name != 'G':
        return None

    returns = extract_returns_section(entry.__doc__ or '')
    if not returns or _returns_graph_or_matrix(returns):
        return None

    return entry


def iter_supported_networkx_metric_names() -> Iterator[str]:
    r"""Yield sorted public NetworkX names that pass ``resolve_supported_networkx_metric``.

    Yields:
        str: Allowlisted function name.
    """
    for name in sorted(dir(nx)):
        if name.startswith('_'):
            continue
        if resolve_supported_networkx_metric(name) is not None:
            yield name


def list_supported_networkx_metric_names() -> list[str]:
    r"""Return all allowlisted public NetworkX metric names.

    Returns:
        list[str]: Sorted names from ``iter_supported_networkx_metric_names``.
    """
    return list(iter_supported_networkx_metric_names())
