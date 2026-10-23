import networkx as nx
import pytest
from server.src.service.graph.networkX_api_client import NetworkXApiClient


def _sample_digraph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_edges_from([('a', 'b'), ('b', 'c'), ('c', 'a')])
    return graph


def test_support_networkX_functions_non_empty_and_sorted() -> None:
    client = NetworkXApiClient()
    supported = client.support_networkX_functions
    assert len(supported) > 0
    assert supported == sorted(supported)
    assert 'pagerank' in supported


def test_get_networkX_function_code_doc_includes_name_and_strips_examples() -> None:
    client = NetworkXApiClient()
    doc = client.get_networkX_function_code_doc('pagerank')
    assert 'Function name: pagerank' in doc
    assert 'G' not in doc.split('Input parameters:')[1].split('Documentation:')[0]
    assert 'Examples' not in doc


def test_get_networkX_function_code_doc_rejects_unsupported() -> None:
    client = NetworkXApiClient()
    with pytest.raises(ValueError, match='not supported'):
        client.get_networkX_function_code_doc('bfs_tree')


def test_execute_networkX_function_triadic_census() -> None:
    client = NetworkXApiClient()
    graph = _sample_digraph()
    census = client.execute_networkX_function(graph, 'triadic_census', {})
    assert isinstance(census, dict)
    assert sum(census.values()) > 0


def test_execute_networkX_function_pagerank() -> None:
    client = NetworkXApiClient()
    graph = _sample_digraph()
    scores = client.execute_networkX_function(graph, 'pagerank', {})
    assert set(scores.keys()) == {'a', 'b', 'c'}
    assert abs(sum(scores.values()) - 1.0) < 1e-6


def test_execute_networkX_function_rejects_unsupported() -> None:
    client = NetworkXApiClient()
    with pytest.raises(ValueError, match='not supported'):
        client.execute_networkX_function(_sample_digraph(), 'bfs_tree', {})
