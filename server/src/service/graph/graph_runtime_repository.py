from typing import Dict, List

from pydantic import BaseModel, Field
from server.src.dto.runtime.graph_modality import GraphModality


class RuntimeGraphRepository(BaseModel):
    r"""In-memory store of graph artifacts for a single prompt request.

    Graphs are keyed by runtime ids (``graph_0``, ``graph_1``, …) assigned on insert.
    The same instance must be shared via ``ToolRuntimeContext`` and agent state so
    new graph ids surface in the dynamic system prompt.

    Attributes:
        repository (Dict[str, GraphModality]): Graph id to ``GraphModality`` payload.
    """

    repository: Dict[str, GraphModality] = Field(
        default_factory=dict,
        description='Runtime graph artifacts keyed by assigned graph id.',
    )

    def get_graph(self, graph_id: str) -> GraphModality | None:
        r"""Look up a graph by runtime id.

        Args:
            graph_id (str): Id returned from ``add_graph`` or listed in agent state.

        Returns:
            GraphModality | None: Stored graph, or ``None`` if ``graph_id`` is unknown.
        """
        return self.repository.get(graph_id)

    def add_graph(self, graph: GraphModality) -> str:
        r"""Store a graph and assign a new runtime id.

        Args:
            graph (GraphModality): Built graph artifact (e.g. from ``GraphModality.from_raw``).

        Returns:
            str: Assigned id (``graph_{n}``) to pass to graph tools and agent state.
        """
        new_graph_id = self._new_graph_id()
        self.repository[new_graph_id] = graph
        return new_graph_id

    def get_graph_ids(self) -> List[str]:
        r"""List graph ids currently in the repository.

        Returns:
            List[str]: Ids in insertion order (Python 3.7+ dict semantics).
        """
        return list(self.repository.keys())

    def _new_graph_id(self) -> str:
        return f'graph_{len(self.repository)}'
