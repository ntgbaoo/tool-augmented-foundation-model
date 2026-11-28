from chatbot.src.dto.runtime.graph_modality import GraphModality
from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository


def _sample_graph() -> GraphModality:
    return GraphModality.from_raw(
        src=['A'],
        dst=['B'],
        relation=['rel'],
    )


def test_add_returns_sequential_ids() -> None:
    repository = RuntimeGraphRepository()

    first_id = repository.add(_sample_graph())
    second_id = repository.add(_sample_graph())

    assert first_id == 'graph_0'
    assert second_id == 'graph_1'
    assert repository.ids() == ['graph_0', 'graph_1']


def test_get_returns_stored_modality() -> None:
    repository = RuntimeGraphRepository()
    graph = _sample_graph()
    graph_id = repository.add(graph)

    assert repository.get(graph_id) == graph
    assert repository.get('missing') is None
