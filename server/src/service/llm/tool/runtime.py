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
    """

    media_repository: RuntimeMediaRepository


class MultimodalAgentState(AgentState):
    r"""Multimodal agent state.

    Attributes:
        image_ids: The list of image ids.
    """

    media_ids: Annotated[list[str], operator.add]
