from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from server.src.dto.request.media import ImageMedia
from server.src.dto.response.prompt_streaming_response import (
    CompleteResponseEvent,
    PromptStreamEventType,
    ResponseDeltaEvent,
    ToolCallEvent,
)
from server.src.exception.llm_exception import (
    LLMProviderException,
    LLMUnsupportedChainException,
)
from server.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from server.src.service.llm.chain.base import ChainType
from server.src.service.llm.llm_service import LLMService
from server.src.service.llm.model.model_spec import LLMModelProvider, LLMModelSpec
from server.src.service.llm.prompt_templates.system_prompt import multimodal_prompt
from server.src.service.llm.tool.runtime import MultimodalAgentState, ToolRuntimeContext
from server.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)


def _model_spec() -> LLMModelSpec:
    return LLMModelSpec(
        provider=LLMModelProvider.GEMINI,
        model_name='gemini-3.1-flash-lite',
        temperature=0.7,
    )


def test_generate_response_returns_chain_output() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    mock_model = MagicMock()
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = 'generated text'
    chain_factory.create.return_value = mock_chain

    service = LLMService(credentials, chain_factory)

    with patch(
        'server.src.service.llm.llm_service.create_chat_model',
        return_value=mock_model,
    ) as mock_create_model:
        result = service.generate_response(
            'hello',
            _model_spec(),
            ChainType.SIMPLE_CHAIN,
        )

    assert result == 'generated text'
    mock_create_model.assert_called_once_with(_model_spec(), credentials)
    chain_factory.create.assert_called_once_with(ChainType.SIMPLE_CHAIN, mock_model)
    mock_chain.invoke.assert_called_once_with({'input': 'hello'})


def test_generate_response_reraises_app_error() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    chain_factory.create.return_value = MagicMock()
    chain_factory.create.return_value.invoke.side_effect = LLMUnsupportedChainException(
        'unsupported chain',
    )

    service = LLMService(credentials, chain_factory)

    with patch(
        'server.src.service.llm.llm_service.create_chat_model', return_value=MagicMock()
    ):
        with pytest.raises(LLMUnsupportedChainException):
            service.generate_response('hello', _model_spec(), ChainType.SIMPLE_CHAIN)


def test_generate_agent_response_returns_agent_output() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    mock_model = MagicMock()
    mock_agent = MagicMock()
    mock_agent.stream.side_effect = lambda *_args, **_kwargs: iter(
        [('messages', (AIMessageChunk(content='agent reply'), {}))],
    )
    mock_tools = [MagicMock()]
    runtime_media_repository = RuntimeMediaRepository()

    service = LLMService(credentials, chain_factory)

    with (
        patch(
            'server.src.service.llm.llm_service.create_chat_model',
            return_value=mock_model,
        ) as mock_create_model,
        patch(
            'server.src.service.llm.llm_service.create_agent',
            return_value=mock_agent,
        ) as mock_create_agent,
    ):
        result = service.generate_agent_response(
            'hello',
            _model_spec(),
            mock_tools,
            runtime_media_repository,
            prompt_request_id='prompt-req-1',
        )

    assert result == 'agent reply'
    mock_create_model.assert_called_once_with(_model_spec(), credentials)
    mock_create_agent.assert_called_once_with(
        mock_model,
        tools=mock_tools,
        state_schema=MultimodalAgentState,
        context_schema=ToolRuntimeContext,
        middleware=[multimodal_prompt],
    )
    stream_args = mock_agent.stream.call_args
    assert stream_args[0][0] == {
        'media_ids': [],
        'graph_ids': [],
        'published_media_urls': [],
        'messages': [HumanMessage(content='hello')],
    }
    context = stream_args[1]['context']
    assert context.media_repository is runtime_media_repository
    assert isinstance(context.graph_repository, RuntimeGraphRepository)
    assert context.prompt_request_id == 'prompt-req-1'


def test_generate_agent_response_passes_runtime_media_ids() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    mock_agent = MagicMock()
    mock_agent.stream.side_effect = lambda *_args, **_kwargs: iter(
        [('messages', (AIMessageChunk(content='agent reply'), {}))],
    )
    runtime_media_repository = RuntimeMediaRepository()
    runtime_media_repository.add(
        ImageMedia(content_type='image/png', data=b'first'),
    )
    runtime_media_repository.add(
        ImageMedia(content_type='image/jpeg', data=b'second'),
    )

    service = LLMService(credentials, chain_factory)

    with (
        patch(
            'server.src.service.llm.llm_service.create_chat_model',
            return_value=MagicMock(),
        ),
        patch(
            'server.src.service.llm.llm_service.create_agent',
            return_value=mock_agent,
        ),
    ):
        service.generate_agent_response(
            'segment the image',
            _model_spec(),
            [],
            runtime_media_repository,
            prompt_request_id='prompt-req-2',
        )

    stream_args = mock_agent.stream.call_args
    assert stream_args[0][0]['media_ids'] == ['image_0', 'image_1']
    assert stream_args[0][0]['graph_ids'] == []
    assert stream_args[1]['context'].media_repository is runtime_media_repository
    assert isinstance(
        stream_args[1]['context'].graph_repository, RuntimeGraphRepository
    )


def test_generate_agent_response_wraps_unexpected_errors() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    mock_agent = MagicMock()
    mock_agent.stream.side_effect = RuntimeError('agent down')

    service = LLMService(credentials, chain_factory)

    with (
        patch(
            'server.src.service.llm.llm_service.create_chat_model',
            return_value=MagicMock(),
        ),
        patch(
            'server.src.service.llm.llm_service.create_agent',
            return_value=mock_agent,
        ),
    ):
        with pytest.raises(
            LLMProviderException,
            match='LLMService: Exception occurred for agent prompt',
        ):
            service.generate_agent_response(
                'hello',
                _model_spec(),
                [],
                RuntimeMediaRepository(),
                prompt_request_id='prompt-req-3',
            )


def test_generate_response_wraps_unexpected_errors() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    chain_factory.create.return_value = MagicMock()
    chain_factory.create.return_value.invoke.side_effect = RuntimeError('provider down')

    service = LLMService(credentials, chain_factory)

    with patch(
        'server.src.service.llm.llm_service.create_chat_model', return_value=MagicMock()
    ):
        with pytest.raises(
            LLMProviderException, match='LLMService: Exception occurred for prompt'
        ):
            service.generate_response('hello', _model_spec(), ChainType.SIMPLE_CHAIN)


def test_parse_message_stream_returns_assistant_text() -> None:
    service = LLMService(MagicMock(), MagicMock())
    chunk = (AIMessageChunk(content='hello'), {})

    assert service._parse_message_stream(chunk) == 'hello'


def test_parse_message_stream_ignores_tool_messages() -> None:
    service = LLMService(MagicMock(), MagicMock())
    chunk = (
        ToolMessage(content='transcript text', tool_call_id='call-1'),
        {},
    )

    assert service._parse_message_stream(chunk) is None


def test_parse_update_stream_builds_tool_call_events() -> None:
    service = LLMService(MagicMock(), MagicMock())
    update_chunk = {
        'agent': {
            'messages': [
                AIMessage(
                    content='',
                    tool_calls=[
                        {
                            'name': 'audio_to_text',
                            'args': {'reason': 'Transcribing audio', 'audio_id': 'a0'},
                            'id': 'call-1',
                            'type': 'tool_call',
                        },
                    ],
                ),
            ],
        },
    }

    events = service._parse_update_stream(update_chunk)

    assert events == [
        ToolCallEvent(
            event_type=PromptStreamEventType.TOOL_CALL,
            reasoning='Transcribing audio',
        ),
    ]


def test_generate_agent_response_publishes_stream_events() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    mock_agent = MagicMock()
    mock_agent.stream.side_effect = lambda *_args, **_kwargs: iter(
        [
            (
                'updates',
                {
                    'agent': {
                        'messages': [
                            AIMessage(
                                content='',
                                tool_calls=[
                                    {
                                        'name': 'tool',
                                        'args': {'reason': 'Working'},
                                        'id': '1',
                                        'type': 'tool_call',
                                    },
                                ],
                            ),
                        ],
                    },
                },
            ),
            ('messages', (AIMessageChunk(content='Done'), {})),
        ],
    )
    publisher = MagicMock()
    service = LLMService(credentials, chain_factory)

    with (
        patch(
            'server.src.service.llm.llm_service.create_chat_model',
            return_value=MagicMock(),
        ),
        patch(
            'server.src.service.llm.llm_service.create_agent',
            return_value=mock_agent,
        ),
    ):
        result = service.generate_agent_response(
            'hello',
            _model_spec(),
            [],
            RuntimeMediaRepository(),
            prompt_request_id='prompt-req-4',
            streaming_event_update_publisher=publisher,
        )

    assert result == 'Done'
    published = [call.args[0] for call in publisher.publish.call_args_list]
    assert published[0].event_type == PromptStreamEventType.TOOL_CALL
    assert published[1] == ResponseDeltaEvent(
        event_type=PromptStreamEventType.RESPONSE_DELTA,
        response_delta='Done',
    )
    assert published[2] == CompleteResponseEvent(
        event_type=PromptStreamEventType.COMPLETE_RESPONSE,
        complete_response='Done',
    )
