import inspect

import networkx as nx

from chatbot.src.service.graph import networkx_supported_metrics as metrics


def test_resolve_includes_common_metric() -> None:
    fn = metrics.resolve_supported_networkx_metric('pagerank')
    assert fn is not None
    assert fn is nx.pagerank


def test_resolve_rejects_denied_graph_builder_name() -> None:
    assert metrics.resolve_supported_networkx_metric('bfs_tree') is None
    assert metrics.resolve_supported_networkx_metric('compose') is None


def test_resolve_rejects_graph_return_in_doc() -> None:
    assert metrics.resolve_supported_networkx_metric('all_triads') is None


def test_resolve_rejects_unknown_name() -> None:
    assert metrics.resolve_supported_networkx_metric('not_a_networkx_fn') is None


def test_list_supported_is_sorted_and_consistent_with_resolve() -> None:
    names = metrics.list_supported_networkx_metric_names()
    assert names == sorted(names)
    assert 'pagerank' in names
    assert 'bfs_tree' not in names
    for name in names:
        assert metrics.resolve_supported_networkx_metric(name) is not None


def test_extract_returns_section_parses_numpydoc() -> None:
    doc = """Summary line.

Returns
-------
value : float
    A number.
"""
    assert 'float' in metrics.extract_returns_section(doc)


def test_strip_networkx_function_doc_removes_examples() -> None:
    doc = """Summary.

Parameters
----------
G : graph

Examples
--------
>>> nx.pagerank(G)

Returns
-------
nodes : dict
    Scores.
"""
    stripped = metrics.strip_networkx_function_doc(doc)
    assert 'Examples' not in stripped
    assert '>>>' not in stripped
    assert 'Returns' in stripped


def test_strip_networkx_function_doc_on_pagerank() -> None:
    stripped = metrics.strip_networkx_function_doc(inspect.getdoc(nx.pagerank) or '')
    assert 'Examples' not in stripped
