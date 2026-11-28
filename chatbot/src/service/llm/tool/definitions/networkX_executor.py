import json
import logging
from typing import Any, Type

from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException
from langgraph.types import Command
from networkx.exception import NetworkXError
from pydantic import BaseModel, Field

from chatbot.src.service.graph.networkX_api_client import NetworkXAPIClient
from chatbot.src.service.llm.tool.definitions.base import (
    BaseToolDefinition,
    RuntimeAwareToolInput,
    ToolExecutionRuntime,
)


class NetworkXExecuteToolInput(RuntimeAwareToolInput):
    r"""Input for running one allowlisted NetworkX metric on a runtime graph.

    Args:
        graph_id (str): Runtime graph id from ``<available_graphs>`` (e.g. ``graph_0``).
        function_name (str): Public NetworkX API name (must appear in the supported
            metrics allowlist).
        function_kwargs (dict): Keyword arguments passed to the NetworkX function.
            Must not include ``G``; the runtime graph is bound in code.
    """

    graph_id: str = Field(
        ...,
        description=(
            'Runtime graph id from <available_graphs>. Build a graph from CSV first '
            'if none is listed.'
        ),
    )
    function_name: str = Field(
        ...,
        description=(
            'Exact allowlisted NetworkX function name (e.g. pagerank, triadic_census). '
            'Use the supported-function search tool to discover names and parameters.'
        ),
    )
    function_kwargs: dict = Field(
        description=(
            'JSON-serializable keyword arguments for the NetworkX function, excluding G.'
        ),
        default_factory=dict,
    )


class NetworkXExecuteToolOutput(BaseModel):
    r"""Structured result after a supported NetworkX function runs successfully.

    Args:
        function_output (Any): Raw return value from NetworkX (also JSON-encoded in
            the tool message content for the LLM).
    """

    function_output: Any = Field(
        ...,
        description='Raw metric result from NetworkX (dict, scalar, etc.).',
    )


def _serialize_networkx_function_output(value: Any) -> str:
    r"""JSON text for LLM-facing tool message content."""
    try:
        return json.dumps(value, default=str, sort_keys=True)
    except TypeError:
        return json.dumps(str(value))


def _tool_exception_from_execution_error(
    exc: BaseException,
    function_name: str,
) -> ToolException:
    r"""Map NetworkX invocation failures to actionable tool errors for the LLM."""
    hint = (
        ' Use the search supported NetworkX functions tool to verify parameter '
        f'names, types, and graph requirements for `{function_name}`, then retry '
        'with corrected function_kwargs.'
    )
    message = str(exc)

    if isinstance(exc, TypeError):
        lower = message.lower()
        if 'unexpected keyword argument' in lower:
            category = 'Unknown or misspelled keyword in function_kwargs'
        elif 'got multiple values for argument' in lower:
            category = 'Invalid function_kwargs (duplicate argument)'
        elif 'missing' in lower and (
            'required' in lower or 'positional' in lower or 'argument' in lower
        ):
            category = 'Missing required arguments in function_kwargs'
        else:
            category = 'Argument types or call signature do not match the NetworkX API'
        return ToolException(f'{category}: {message}.{hint}')

    if isinstance(exc, ValueError):
        return ToolException(
            f'Invalid argument value or precondition for `{function_name}`: '
            f'{message}.{hint}'
        )

    if isinstance(exc, NetworkXError):
        return ToolException(
            f'NetworkX error ({type(exc).__name__}) for `{function_name}` on this '
            f'graph: {message}.{hint}'
        )

    logging.warning(
        'NetworkXExecuteTool: unexpected error running %s',
        function_name,
    )
    return ToolException(
        f'Unexpected error while running `{function_name}`: {message}. '
        'Try different function_kwargs or another supported function.'
    )


class NetworkXExecuteTool(BaseToolDefinition):
    r"""Execute one allowlisted NetworkX graph metric on a runtime repository graph.

    Resolves ``function_name`` via ``NetworkXAPIClient``, binds the stored
    ``nx.DiGraph``, and returns serialized JSON in the tool message plus the raw
    value in the message artifact.

    Args:
        networkX_api_client (NetworkXAPIClient): Client used to validate names, run
            metrics, and fuzzy-match typos in error messages.
    """

    name: str = 'networkX_function_executer'
    description: str = """
        Run one allowlisted NetworkX graph metric on a runtime graph. Pass graph_id
        from <available_graphs>, an exact supported function_name, and
        function_kwargs for that API (never pass G; the graph is injected).

        Before calling: use the search supported NetworkX functions tool to pick a
        valid function_name and read its parameter signature and documentation.
        Supply function_kwargs that match those required and optional parameters
        (names and types). Wrong names raise parameter errors; wrong values or
        incompatible graphs raise value or NetworkX errors.

        Returns JSON-encoded metric output in the tool message. Use after a graph
        exists in the repository (e.g. via build_graph_from_csv).
    """

    args_schema: Type[BaseModel] = NetworkXExecuteToolInput

    networkX_api_client: NetworkXAPIClient = Field(
        ...,
        description='Allowlisted NetworkX metric resolver and executor.',
    )

    def execute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        input = NetworkXExecuteToolInput.model_validate(kwargs)

        graph_repository = runtime.context.graph_repository
        graph_modality = graph_repository.get(input.graph_id)

        if graph_modality is None:
            logging.warning(
                '%s: graph id %s not found in repository.',
                self.__class__.__name__,
                input.graph_id,
            )
            raise ToolException(
                f'Provided graph id {input.graph_id} does not exist. '
                f'Please call the tool again and select graph id from this list: '
                f'{graph_repository.ids()}'
            )

        if (
            input.function_name
            not in self.networkX_api_client.support_networkX_functions
        ):
            closely_match_function_names = (
                self.networkX_api_client.find_similar_support_functions(
                    input.function_name, top_k=2
                )
            )
            has_closely_match_function_name = len(closely_match_function_names) > 0

            suggestion = ''
            if has_closely_match_function_name:
                names = ' or '.join(closely_match_function_names)
                suggestion = f' Do you mean {names}?'
            raise ToolException(
                f'Provided function name {input.function_name} is not supported. '
                f'{suggestion} '
                'Please use tool to search for relevant networkX functions that are '
                'being supported and call back this tool with the correct function '
                'that is supported.'
            )

        try:
            output = self.networkX_api_client.execute_networkX_function(
                graph=graph_modality.networkx_graph,
                func_name=input.function_name,
                kwargs=input.function_kwargs,
            )
        except Exception as e:
            raise _tool_exception_from_execution_error(e, input.function_name) from e

        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content=_serialize_networkx_function_output(output),
                        tool_call_id=runtime.tool_call_id,
                        artifact=NetworkXExecuteToolOutput(function_output=output),
                    )
                ],
            },
        )
