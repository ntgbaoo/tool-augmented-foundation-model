from typing import Dict, List

from pydantic import BaseModel, Field

from chatbot.src.dto.runtime.graph_modality import GraphModality


class RuntimeGraphRepository(BaseModel):
    r"""In-memory store of graph artifacts for a single prompt request.

    Graphs are keyed by runtime ids (``graph_0``, ``graph_1``, …) assigned on insert.
    The same instance must be shared via ``ToolRuntimeContext`` and agent state so
    new graph ids surface in the dynamic system prompt.

    Implements ``RuntimeArtifactRepository[GraphModality]`` (see ``tool.runtime``).

    Attributes:
        repository (Dict[str, GraphModality]): Graph id to ``GraphModality`` payload.
    """

    repository: Dict[str, GraphModality] = Field(
        default_factory=dict,
        description='Runtime graph artifacts keyed by assigned graph id.',
    )

    def get(self, artifact_id: str) -> GraphModality | None:
        r"""Look up a graph by runtime id.

        Args:
            artifact_id (str): Id returned from ``add`` or listed in agent state.

        Returns:
            GraphModality | None: Stored graph, or ``None`` if unknown.
        """
        return self.repository.get(artifact_id)

    def add(self, artifact: GraphModality) -> str:
        r"""Store a graph and assign a new runtime id.

        Args:
            artifact (GraphModality): Built graph (e.g. from ``GraphModality.from_raw``).

        Returns:
            str: Assigned id (``graph_{n}``) for tools and agent state.
        """
        graph_id = self._new_graph_id()
        self.repository[graph_id] = artifact
        return graph_id

    def ids(self) -> List[str]:
        r"""List graph ids currently in the repository.

        Returns:
            List[str]: Ids in insertion order (Python 3.7+ dict semantics).
        """
        return list(self.repository.keys())

    def _new_graph_id(self) -> str:
        return f'graph_{len(self.repository)}'
