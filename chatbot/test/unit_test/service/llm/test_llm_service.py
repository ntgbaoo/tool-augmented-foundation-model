from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from chatbot.src.dto.request.media import ImageMedia
from chatbot.src.dto.response.prompt_streaming_response import (
    CompleteResponseEvent,
    PromptStreamEventType,
    ResponseDeltaEvent,
    ToolCallEvent,
)
from chatbot.src.exception.llm_exception import (
    LLMProviderException,
    LLMUnsupportedChainException,
)
from chatbot.src.model.prompt_model import (
    ConversationModel,
    PromptRequestModel,
    PromptRequestResponsePairModel,
    PromptRequestStatus,
    PromptResponseModel,
)
from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from chatbot.src.service.llm.chain.base import ChainType
from chatbot.src.service.llm.llm_service import LLMService
from chatbot.src.service.llm.model.model_spec import LLMModelProvider, LLMModelSpec
from chatbot.src.service.llm.prompt_templates.system_prompt import multimodal_prompt
from chatbot.src.service.llm.tool.runtime import (
    MultimodalAgentState,
    ToolRuntimeContext,
)
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)


def _model_spec() -> LLMModelSpec:
    return LLMModelSpec(
        provider=LLMModelProvider.GEMINI,
        model_name='gemini-3.1-flash-lite',
        temperature=0.7,
    )


def _empty_conversation() -> ConversationModel:
    return ConversationModel(conversation_id=str(uuid4()), conversation=[])


def _agent_kwargs(**overrides):
    values = {
        'prompt': 'hello',
        'spec': _model_spec(),
        'tools': [],
        'runtime_media_repository': RuntimeMediaRepository(),
        'prompt_request_id': 'prompt-req-1',
        'conversation': _empty_conversation(),
        'fingerprint_id': 'fp-1',
    }
    values.update(overrides)
    return values


def test_generate_response_returns_chain_output() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    mock_model = MagicMock()
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = 'generated text'
    chain_factory.create.return_value = mock_chain

    service = LLMService(credentials, chain_factory, memory_store=MagicMock())

    with patch(
        'chatbot.src.service.llm.llm_service.create_chat_model',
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

    service = LLMService(credentials, chain_factory, memory_store=MagicMock())

    with patch(
        'chatbot.src.service.llm.llm_service.create_chat_model',
        return_value=MagicMock(),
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
    memory_store = MagicMock()

    service = LLMService(credentials, chain_factory, memory_store=memory_store)

    with (
        patch(
            'chatbot.src.service.llm.llm_service.create_chat_model',
            return_value=mock_model,
        ) as mock_create_model,
        patch(
            'chatbot.src.service.llm.llm_service.create_agent',
            return_value=mock_agent,
        ) as mock_create_agent,
    ):
        result = service.generate_agent_response(
            **_agent_kwargs(
                tools=mock_tools,
                runtime_media_repository=runtime_media_repository,
            ),
        )

    assert result == 'agent reply'
    mock_create_model.assert_called_once_with(_model_spec(), credentials)
    create_kwargs = mock_create_agent.call_args.kwargs
    assert mock_create_agent.call_args.args == (mock_model,)
    assert create_kwargs['tools'][0] is mock_tools[0]
    assert len(create_kwargs['tools']) == 3
    assert create_kwargs['store'] is memory_store
    assert create_kwargs['state_schema'] is MultimodalAgentState
    assert create_kwargs['context_schema'] is ToolRuntimeContext
    assert isinstance(create_kwargs['middleware'][0], SummarizationMiddleware)
    assert create_kwargs['middleware'][1] is multimodal_prompt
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
    assert stream_args[1]['config'] == {
        'configurable': {'fingerprint_id': 'fp-1'},
    }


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

    service = LLMService(credentials, chain_factory, memory_store=MagicMock())

    with (
        patch(
            'chatbot.src.service.llm.llm_service.create_chat_model',
            return_value=MagicMock(),
        ),
        patch(
            'chatbot.src.service.llm.llm_service.create_agent',
            return_value=mock_agent,
        ),
    ):
        service.generate_agent_response(
            **_agent_kwargs(
                prompt='segment the image',
                runtime_media_repository=runtime_media_repository,
                prompt_request_id='prompt-req-2',
            ),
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

    service = LLMService(credentials, chain_factory, memory_store=MagicMock())

    with (
        patch(
            'chatbot.src.service.llm.llm_service.create_chat_model',
            return_value=MagicMock(),
        ),
        patch(
            'chatbot.src.service.llm.llm_service.create_agent',
            return_value=mock_agent,
        ),
    ):
        with pytest.raises(
            LLMProviderException,
            match='LLMService: Exception occurred for agent prompt',
        ):
            service.generate_agent_response(
                **_agent_kwargs(prompt_request_id='prompt-req-3'),
            )


def test_generate_response_wraps_unexpected_errors() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    chain_factory.create.return_value = MagicMock()
    chain_factory.create.return_value.invoke.side_effect = RuntimeError('provider down')

    service = LLMService(credentials, chain_factory, memory_store=MagicMock())

    with patch(
        'chatbot.src.service.llm.llm_service.create_chat_model',
        return_value=MagicMock(),
    ):
        with pytest.raises(
            LLMProviderException, match='LLMService: Exception occurred for prompt'
        ):
            service.generate_response('hello', _model_spec(), ChainType.SIMPLE_CHAIN)


def test_parse_message_stream_returns_assistant_text() -> None:
    service = LLMService(MagicMock(), MagicMock(), memory_store=MagicMock())
    chunk = (AIMessageChunk(content='hello'), {})

    assert service._parse_message_stream(chunk) == 'hello'


def test_parse_message_stream_ignores_tool_messages() -> None:
    service = LLMService(MagicMock(), MagicMock(), memory_store=MagicMock())
    chunk = (
        ToolMessage(content='transcript text', tool_call_id='call-1'),
        {},
    )

    assert service._parse_message_stream(chunk) is None


def test_parse_update_stream_builds_tool_call_events() -> None:
    service = LLMService(MagicMock(), MagicMock(), memory_store=MagicMock())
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


def test_parse_update_stream_skips_none_node_updates() -> None:
    service = LLMService(MagicMock(), MagicMock(), memory_store=MagicMock())

    events = service._parse_update_stream({'summarization': None, 'tools': None})

    assert events == []


def test_prepare_conversation_context_includes_prior_pairs() -> None:
    service = LLMService(MagicMock(), MagicMock(), memory_store=MagicMock())
    now = datetime.now(timezone.utc)
    conversation_id = str(uuid4())
    conversation = ConversationModel(
        conversation_id=conversation_id,
        conversation=[
            PromptRequestResponsePairModel(
                index=0,
                request=PromptRequestModel(
                    fingerprint_id='fp-1',
                    prompt_request_id=str(uuid4()),
                    conversation_id=conversation_id,
                    prompt='previous question',
                    status=PromptRequestStatus.COMPLETED,
                    created_at=now,
                    updated_at=now,
                ),
                response=PromptResponseModel(
                    prompt_request_id=str(uuid4()),
                    prompt_response_id=str(uuid4()),
                    response='previous answer',
                    created_at=now,
                ),
            ),
        ],
    )

    messages = service._prepare_conversation_context('current question', conversation)

    assert messages == [
        HumanMessage(content='previous question'),
        AIMessage(content='previous answer'),
        HumanMessage(content='current question'),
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
    service = LLMService(credentials, chain_factory, memory_store=MagicMock())

    with (
        patch(
            'chatbot.src.service.llm.llm_service.create_chat_model',
            return_value=MagicMock(),
        ),
        patch(
            'chatbot.src.service.llm.llm_service.create_agent',
            return_value=mock_agent,
        ),
    ):
        result = service.generate_agent_response(
            **_agent_kwargs(
                prompt_request_id='prompt-req-4',
                streaming_event_update_publisher=publisher,
            ),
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
