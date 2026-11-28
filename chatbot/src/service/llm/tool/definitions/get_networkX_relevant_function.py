import logging
from typing import Any, Type

from langchain_core.embeddings import Embeddings
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from chatbot.src.service.llm.tool.definitions.base import (
    BaseToolDefinition,
    RuntimeAwareToolInput,
    ToolExecutionRuntime,
)
from chatbot.src.service.postgres.networkX_function_doc_vector_store import (
    NetworkXFunctionDocVectorStorePostgres,
)

TOP_K = 3


class GetNetworkXRelevantFunctionToolInput(RuntimeAwareToolInput):
    r"""Input for searching allowlisted NetworkX functions by intent.

    Args:
        intent (str): What the caller wants to compute on the graph.
    """

    intent: str = Field(
        ...,
        min_length=1,
        description=(
            'What to compute or measure on the graph, in plain language '
            '(e.g. "rank nodes by incoming links").'
        ),
    )


class NetworkXRelevantFunction(BaseModel):
    r"""One allowlisted NetworkX function matched to the search intent."""

    function_name: str = Field(
        ...,
        description='Exact allowlisted NetworkX API name to pass to the executor.',
    )
    document: str = Field(
        ...,
        description='Function signature and documentation for that API.',
    )


class GetNetworkXRelevantFunctionToolOutput(BaseModel):
    r"""Closest allowlisted NetworkX functions for an intent."""

    functions: list[NetworkXRelevantFunction] = Field(
        ...,
        description='Matches ordered by similarity, best first.',
    )


class GetNetworkXRelevantFunctionTool(BaseToolDefinition):
    r"""Search the NetworkX function-doc vector store for APIs matching an intent.

    Embeds ``intent`` and returns the closest allowlisted function names and docs
    so a later executor call can use an exact ``function_name``.

    Args:
        networkX_function_doc_vector_store (NetworkXFunctionDocVectorStorePostgres):
            pgvector index of allowlisted function docs.
        embedding_model (Embeddings): Model used to embed the search intent.
    """

    name: str = 'get_networkX_relevant_function'
    description: str = """
        Search allowlisted NetworkX functions by what you want to compute.
        Pass a short intent. Returns the closest function_name values and their
        documentation, best match first.

        Call this before networkX_function_executer. Use a returned function_name
        exactly, and build function_kwargs from that function's documentation.
    """
    args_schema: Type[BaseModel] = GetNetworkXRelevantFunctionToolInput

    networkX_function_doc_vector_store: NetworkXFunctionDocVectorStorePostgres
    embedding_model: Embeddings

    def execute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        r"""Embed ``intent`` and return the closest allowlisted NetworkX functions.

        Args:
            runtime (ToolExecutionRuntime): Injected LangGraph tool runtime.
            **kwargs: Validated as ``GetNetworkXRelevantFunctionToolInput``.

        Returns:
            Command: State update with a JSON ``ToolMessage`` of matched
            ``function_name`` and ``document`` values, best match first.
        """
        logging.info(f'{self.__class__.__name__} executing with input: {kwargs}')
        tool_input = GetNetworkXRelevantFunctionToolInput.model_validate(kwargs)
        query_embedding = self.embedding_model.embed_query(tool_input.intent)
        matches = self.networkX_function_doc_vector_store.search(
            query_embedding,
            TOP_K,
        )
        function_names = [match.function_name for match in matches]
        if not function_names:
            logging.warning(
                f'{self.__class__.__name__} found no NetworkX functions for intent '
                f'{tool_input.intent!r}.'
            )
        else:
            logging.info(
                f'{self.__class__.__name__} matched NetworkX functions: {function_names}.'
            )
        output = GetNetworkXRelevantFunctionToolOutput(
            functions=[
                NetworkXRelevantFunction(
                    function_name=match.function_name,
                    document=match.document,
                )
                for match in matches
            ]
        )
        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content=output.model_dump_json(),
                        tool_call_id=runtime.tool_call_id,
                        artifact=output,
                    )
                ],
            }
        )
