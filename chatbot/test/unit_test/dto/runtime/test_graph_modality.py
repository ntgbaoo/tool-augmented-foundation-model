import networkx as nx
import pytest

from chatbot.src.dto.runtime.graph_modality import GraphModality


def test_from_raw_assigns_stable_node_and_relation_indices() -> None:
    graph = GraphModality.from_raw(
        src=['Alice', 'Bob', 'Alice'],
        dst=['Bob', 'Carol', 'Bob'],
        relation=['knows', 'knows', 'knows'],
    )

    assert graph.src_idx == [0, 1, 0]
    assert graph.dst_idx == [1, 2, 1]
    assert graph.relation_idx == [0, 0, 0]
    assert graph.node_idx_map == {0: 'Alice', 1: 'Bob', 2: 'Carol'}
    assert graph.relation_idx_map == {0: 'knows'}


def test_from_raw_normalizes_labels() -> None:
    graph = GraphModality.from_raw(
        src=['  foo bar '],
        dst=['foo_bar'],
        relation=[' rel '],
    )

    assert graph.node_idx_map[0] == 'foo_bar'
    assert graph.relation_idx_map[0] == 'rel'


def test_from_raw_raises_when_lengths_differ() -> None:
    with pytest.raises(ValueError, match='Lengths of src, dst and relation'):
        GraphModality.from_raw(src=['a'], dst=['b', 'c'], relation=['r'])


def test_validate_mapping_raises_when_index_missing_from_map() -> None:
    with pytest.raises(ValueError, match='do not align with nodes in mapping'):
        GraphModality(
            src_idx=[0],
            dst_idx=[1],
            relation_idx=[0],
            node_idx_map={0: 'only_src'},
            relation_idx_map={0: 'rel'},
        )


def test_networkx_graph_uses_labels_and_caches() -> None:
    graph = GraphModality.from_raw(
        src=['A'],
        dst=['B'],
        relation=['link'],
    )

    nx_graph = graph.networkx_graph
    assert isinstance(nx_graph, nx.DiGraph)
    assert nx_graph.has_edge('A', 'B')
    assert nx_graph.edges['A', 'B']['relation'] == 'link'
    assert graph.networkx_graph is nx_graph
