import json
from unittest.mock import MagicMock

import networkx as nx
import pytest
from langchain_core.tools import ToolException
from langgraph.types import Command
from networkx.exception import NetworkXError

from chatbot.src.dto.runtime.graph_modality import GraphModality
from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from chatbot.src.service.graph.networkX_api_client import NetworkXAPIClient
from chatbot.src.service.llm.tool.definitions.base import ToolExecutionRuntime
from chatbot.src.service.llm.tool.definitions.networkX_executor import (
    NetworkXExecuteTool,
    NetworkXExecuteToolOutput,
    _serialize_networkx_function_output,
    _tool_exception_from_execution_error,
)
from chatbot.src.service.llm.tool.runtime import ToolRuntimeContext
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)
from chatbot.test.unit_test.service.llm.tool.constants import TOOL_REASON


def _triangle_graph_modality() -> GraphModality:
    return GraphModality.from_raw(
        src=['a', 'b', 'c'],
        dst=['b', 'c', 'a'],
        relation=['r', 'r', 'r'],
    )


def _runtime(
    graph_repository: RuntimeGraphRepository | None = None,
    tool_call_id: str = 'call_1',
) -> ToolExecutionRuntime:
    runtime = MagicMock(spec=ToolExecutionRuntime)
    runtime.context = ToolRuntimeContext(
        media_repository=RuntimeMediaRepository(),
        graph_repository=graph_repository or RuntimeGraphRepository(),
        prompt_request_id='prompt-req-1',
    )
    runtime.tool_call_id = tool_call_id
    return runtime


def _tool_kwargs(
    graph_id: str = 'graph_0',
    function_name: str = 'pagerank',
    function_kwargs: dict | None = None,
) -> dict:
    return {
        'reason': TOOL_REASON,
        'graph_id': graph_id,
        'function_name': function_name,
        'function_kwargs': function_kwargs if function_kwargs is not None else {},
    }


def test_serialize_networkx_function_output_serializes_dict_as_json() -> None:
    payload = {'b': 0.2, 'a': 0.8}
    assert _serialize_networkx_function_output(payload) == json.dumps(
        payload, sort_keys=True
    )


def test_serialize_networkx_function_output_falls_back_when_json_dumps_fails() -> None:
    value = {(1, 2): 'nested'}
    result = _serialize_networkx_function_output(value)
    assert result == json.dumps(str(value))


def test_tool_exception_from_execution_error_type_error_unknown_keyword() -> None:
    exc = TypeError("pagerank() got an unexpected keyword argument 'typo'")
    message = str(_tool_exception_from_execution_error(exc, 'pagerank'))
    assert 'Unknown or misspelled keyword' in message
    assert 'pagerank' in message


def test_tool_exception_from_execution_error_type_error_duplicate_argument() -> None:
    exc = TypeError('pagerank() got multiple values for argument G')
    message = str(_tool_exception_from_execution_error(exc, 'pagerank'))
    assert 'duplicate argument' in message


def test_tool_exception_from_execution_error_type_error_missing_required() -> None:
    exc = TypeError("foo() missing 1 required positional argument: 'x'")
    message = str(_tool_exception_from_execution_error(exc, 'foo'))
    assert 'Missing required arguments' in message


def test_tool_exception_from_execution_error_type_error_generic_signature() -> None:
    exc = TypeError('must be real number, not str')
    message = str(_tool_exception_from_execution_error(exc, 'foo'))
    assert 'Argument types or call signature' in message


def test_tool_exception_from_execution_error_value_error() -> None:
    exc = ValueError('alpha must be between 0 and 1')
    message = str(_tool_exception_from_execution_error(exc, 'pagerank'))
    assert 'Invalid argument value or precondition' in message
    assert 'alpha must be between 0 and 1' in message


def test_tool_exception_from_execution_error_networkx_error() -> None:
    class SampleNetworkXError(NetworkXError):
        pass

    exc = SampleNetworkXError('not defined for empty graph')
    message = str(_tool_exception_from_execution_error(exc, 'density'))
    assert 'NetworkX error (SampleNetworkXError)' in message


def test_tool_exception_from_execution_error_unexpected_error() -> None:
    exc = RuntimeError('boom')
    message = str(_tool_exception_from_execution_error(exc, 'pagerank'))
    assert 'Unexpected error while running `pagerank`' in message
    assert 'boom' in message


def test_execute_runs_supported_function_and_returns_json_message() -> None:
    graph_repository = RuntimeGraphRepository()
    graph_repository.add(_triangle_graph_modality())
    tool = NetworkXExecuteTool(networkX_api_client=NetworkXAPIClient())
    runtime = _runtime(graph_repository)

    result = tool.execute(runtime, **_tool_kwargs())

    assert isinstance(result, Command)
    assert result.update is not None
    message = result.update['messages'][0]
    assert message.tool_call_id == 'call_1'
    assert isinstance(message.artifact, NetworkXExecuteToolOutput)
    parsed = json.loads(message.content)
    assert set(parsed.keys()) == {'a', 'b', 'c'}
    assert abs(sum(parsed.values()) - 1.0) < 1e-6
    assert set(message.artifact.function_output.keys()) == {'a', 'b', 'c'}


def test_execute_raises_when_graph_id_missing() -> None:
    tool = NetworkXExecuteTool(networkX_api_client=NetworkXAPIClient())
    runtime = _runtime(RuntimeGraphRepository())

    with pytest.raises(ToolException, match='does not exist'):
        tool.execute(runtime, **_tool_kwargs(graph_id='graph_99'))


def test_execute_raises_when_function_not_supported_with_suggestion() -> None:
    graph_repository = RuntimeGraphRepository()
    graph_repository.add(_triangle_graph_modality())
    tool = NetworkXExecuteTool(networkX_api_client=NetworkXAPIClient())
    runtime = _runtime(graph_repository)

    with pytest.raises(ToolException, match='not supported') as raised:
        tool.execute(runtime, **_tool_kwargs(function_name='pageran'))

    assert 'Do you mean pagerank' in str(raised.value)


def test_execute_maps_bad_kwargs_to_tool_exception() -> None:
    graph_repository = RuntimeGraphRepository()
    graph_repository.add(_triangle_graph_modality())
    tool = NetworkXExecuteTool(networkX_api_client=NetworkXAPIClient())
    runtime = _runtime(graph_repository)

    with pytest.raises(ToolException, match='Unknown or misspelled keyword'):
        tool.execute(
            runtime,
            **_tool_kwargs(function_kwargs={'not_a_real_kwarg': 1}),
        )


def test_execute_passes_graph_from_modality_to_client() -> None:
    graph_repository = RuntimeGraphRepository()
    graph_repository.add(_triangle_graph_modality())
    client = MagicMock(spec=NetworkXAPIClient)
    client.support_networkX_functions = {'triadic_census'}
    client.execute_networkX_function.return_value = {'030': 1}
    tool = NetworkXExecuteTool(networkX_api_client=client)
    runtime = _runtime(graph_repository)

    tool.execute(
        runtime,
        **_tool_kwargs(function_name='triadic_census', function_kwargs={}),
    )

    call_kwargs = client.execute_networkX_function.call_args.kwargs
    assert isinstance(call_kwargs['graph'], nx.DiGraph)
    assert call_kwargs['func_name'] == 'triadic_census'
    assert call_kwargs['kwargs'] == {}
