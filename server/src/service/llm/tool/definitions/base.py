from abc import ABC, abstractmethod
from typing import Any, Literal

from langchain_core.tools import BaseTool
from pydantic import BaseModel


class BaseToolDefinition(BaseTool, ABC):
    """Base class for all tool definitions."""

    return_direct: bool = False
    response_format: Literal['content_and_artifact'] = 'content_and_artifact'

    def _run(self, **kwargs: Any) -> tuple[str, BaseModel]:
        r"""Run the tool (LangChain contract method).

        Args:
            **kwargs: The arguments to pass to the tool.

        Returns:
            A tuple of LLM-facing summary content and the full tool artifact.
        """
        result = self.execute(**kwargs)
        return self.to_content(result), result

    async def _arun(self, **kwargs: Any) -> tuple[str, BaseModel]:
        r"""Run the tool asynchronously (LangChain contract method).

        Args:
            **kwargs: The arguments to pass to the tool.

        Returns:
            A tuple of LLM-facing summary content and the full tool artifact.
        """
        result = await self.aexecute(**kwargs)
        return self.to_content(result), result

    @abstractmethod
    def execute(self, **kwargs: Any) -> BaseModel:
        r"""Execute the tool.

        Args:
            **kwargs: The arguments to pass to the tool.

        Returns:
            The result of the tool execution.
        """
        ...

    async def aexecute(self, **kwargs: Any) -> BaseModel:
        r"""Execute the tool asynchronously.

        Args:
            **kwargs: The arguments to pass to the tool.

        Returns:
            The result of the tool execution.
        """
        return self.execute(**kwargs)

    @abstractmethod
    def to_content(self, result: BaseModel) -> str:
        r"""Build a short summary for the LLM.

        Args:
            result: The structured tool output.

        Returns:
            A concise string passed to the LLM as tool message content.
        """
        ...
