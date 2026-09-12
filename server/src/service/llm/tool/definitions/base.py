from abc import ABC, abstractmethod
from typing import Annotated, Any, Literal

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, InjectedToolArg
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict
from server.src.service.llm.tool.runtime import MultimodalAgentState, ToolRuntimeContext

ToolExecutionRuntime = ToolRuntime[
    ToolRuntimeContext,
    MultimodalAgentState,
]


class RuntimeAwareToolInput(BaseModel):
    r"""Base input schema for tools that receive LangGraph-injected runtime context.

    The ``runtime`` field is supplied by LangGraph at execution time and is
    excluded from the JSON schema sent to the language model.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    runtime: Annotated[
        ToolRuntime[ToolRuntimeContext, MultimodalAgentState] | None,
        InjectedToolArg,
    ] = None


class BaseToolDefinition(BaseTool, ABC):
    """Base class for all tool definitions."""

    return_direct: bool = False
    response_format: Literal['content'] = 'content'
    handle_tool_error: bool = True
    handle_validation_error: bool = True

    def _run(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        r"""Run the tool (LangChain contract method).

        Args:
            runtime: The tool runtime.
            **kwargs: The arguments to pass to the tool.

        Returns:
            A command to execute the tool.
        """
        return self.execute(runtime, **kwargs)

    async def _arun(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        r"""Run the tool asynchronously (LangChain contract method).

        Args:
            runtime: The tool runtime.
            **kwargs: The arguments to pass to the tool.

        Returns:
            A command to execute the tool.
        """
        return await self.aexecute(runtime, **kwargs)

    @abstractmethod
    def execute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        r"""Execute the tool.

        Args:
            runtime: The tool runtime.
            **kwargs: The arguments to pass to the tool.

        Returns:
            A command to execute the tool.
        """
        ...

    async def aexecute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        r"""Execute the tool asynchronously.

        Args:
            runtime: The tool runtime.
            **kwargs: The arguments to pass to the tool.

        Returns:
            A command to execute the tool.
        """
        return self.execute(runtime, **kwargs)
