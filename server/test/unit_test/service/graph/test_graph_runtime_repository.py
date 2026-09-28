from server.src.dto.runtime.graph_modality import GraphModality
from server.src.service.graph.graph_runtime_repository import RuntimeGraphRepository


def _sample_graph() -> GraphModality:
    return GraphModality.from_raw(
        src=['A'],
        dst=['B'],
        relation=['rel'],
    )


def test_add_graph_returns_sequential_ids() -> None:
    repository = RuntimeGraphRepository()

    first_id = repository.add_graph(_sample_graph())
    second_id = repository.add_graph(_sample_graph())

    assert first_id == 'graph_0'
    assert second_id == 'graph_1'
    assert repository.get_graph_ids() == ['graph_0', 'graph_1']


def test_get_graph_returns_stored_modality() -> None:
    repository = RuntimeGraphRepository()
    graph = _sample_graph()
    graph_id = repository.add_graph(graph)

    assert repository.get_graph(graph_id) == graph
    assert repository.get_graph('missing') is None
