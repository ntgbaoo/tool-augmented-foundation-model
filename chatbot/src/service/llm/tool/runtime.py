import operator
from typing import Annotated, Protocol, TypeVar

from langchain.agents import AgentState
from pydantic import BaseModel, ConfigDict

from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)

T = TypeVar('T')


class RuntimeArtifactRepository(Protocol[T]):
    r"""Contract for in-memory runtime artifact stores used by tools.

    Implementations assign ids on ``add`` and expose stable ``get`` / ``ids``.
    """

    def get(self, artifact_id: str) -> T | None:
        r"""Return the artifact for ``artifact_id``, or ``None`` if missing."""
        ...

    def add(self, artifact: T) -> str:
        r"""Store ``artifact`` and return its assigned runtime id."""
        ...

    def ids(self) -> list[str]:
        r"""Return artifact ids in insertion order."""
        ...


class ToolRuntimeContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    r"""Immutable per-request dependencies passed into LangGraph tools.

    Attributes:
        media_repository (RuntimeMediaRepository): Prompt-attached and tool-produced media.
        graph_repository (RuntimeGraphRepository): Graphs built during the agent run.
        prompt_request_id (str): Request id for scoped storage (e.g. S3 publish prefix).
    """

    media_repository: RuntimeMediaRepository
    graph_repository: RuntimeGraphRepository
    prompt_request_id: str


class MultimodalAgentState(AgentState):
    r"""Multimodal agent state.

    Attributes:
        media_ids: Runtime media IDs accumulated across tool calls.
        graph_ids: Runtime graph IDs accumulated across tool calls.
        published_media_urls: Presigned display URLs from publish_media_for_display.
    """

    media_ids: Annotated[list[str], operator.add]
    graph_ids: Annotated[list[str], operator.add]
    published_media_urls: Annotated[list[str], operator.add]
