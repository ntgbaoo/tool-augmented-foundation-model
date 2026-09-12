import operator
from typing import Annotated

from langchain.agents import AgentState
from pydantic import BaseModel, ConfigDict
from server.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)


class ToolRuntimeContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    r"""
    Tool runtime context.

    Attributes:
        media_repository: The media repository.
        prompt_request_id: Id of the request being executed
    """

    media_repository: RuntimeMediaRepository
    prompt_request_id: str


class MultimodalAgentState(AgentState):
    r"""Multimodal agent state.

    Attributes:
        media_ids: Runtime media IDs accumulated across tool calls.
        published_media_urls: Presigned display URLs from publish_media_for_display.
    """

    media_ids: Annotated[list[str], operator.add]
    published_media_urls: Annotated[list[str], operator.add]
