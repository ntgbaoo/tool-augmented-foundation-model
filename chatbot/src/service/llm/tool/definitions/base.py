import logging
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Annotated, Any, Iterator, Literal

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, InjectedToolArg
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field

from chatbot.src.service.llm.tool.runtime import (
    MultimodalAgentState,
    ToolRuntimeContext,
)
from chatbot.src.utils.torch_util import release_torch_memory

ToolExecutionRuntime = ToolRuntime[
    ToolRuntimeContext,
    MultimodalAgentState,
]


class RuntimeAwareToolInput(BaseModel):
    r"""Base input schema for tools that receive LangGraph-injected runtime context.

    The ``runtime`` field is supplied by LangGraph at execution time and is
    excluded from the JSON schema sent to the language model.

    The ``reason`` field is user-facing progress text streamed to clients before
    the tool runs; it must not contain internal ids or tool arguments.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    reason: str = Field(
        description=('User-friendly explaination why you are calling this tool. '),
        min_length=1,
    )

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


class ModelWeightToolDefinition(BaseToolDefinition):
    r"""Base for tools that load PyTorch (or similar) weights per invocation.

    Subclasses implement ``load_model_weights`` and run inference inside
    ``use_model_weights()`` so load and cleanup stay paired.
    """

    @abstractmethod
    def load_model_weights(self) -> Any:
        r"""Load model artifacts for one tool run.

        Returns:
            Any: One module, or a tuple/dict of modules and processors. Returned
                objects should only be used inside ``use_model_weights()``.
        """
        ...

    @contextmanager
    def use_model_weights(self) -> Iterator[Any]:
        r"""Load weights for this run and release GPU memory afterward."""
        logging.info('%s loading model weights', self.__class__.__name__)
        loaded = self.load_model_weights()
        try:
            yield loaded
        finally:
            release_torch_memory(loaded)
