from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from redis import Redis

from chatbot.src.dto.request.media import MediaKind
from chatbot.src.dto.response.prompt_streaming_response import PromptStreamEventType
from chatbot.src.model.media_model import MediaModel
from chatbot.src.model.prompt_model import (
    ConversationModel,
    PromptRequestModel,
    PromptRequestStatus,
    PromptResponseModel,
)
from chatbot.src.repository.prompt_repository import PromptRepositoryBase
from chatbot.src.service.llm.chain.base import ChainType
from chatbot.src.service.llm.config.register import AgentRuntimeConfiguration
from chatbot.src.service.llm.model.model_spec import (
    GeminiModel,
    LLMModelProvider,
    LLMModelSpec,
)
from chatbot.src.service.llm.StreamingUpdatePublisher import (
    RedisStreamingUpdatePublisher,
)
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)
from chatbot.src.tasks import prompt_task


def _prompt_request_model() -> PromptRequestModel:
    now = datetime.now(timezone.utc)
    return PromptRequestModel(
        fingerprint_id='fp-1',
        prompt_request_id=str(uuid4()),
        conversation_id=str(uuid4()),
        prompt='hello',
        status=PromptRequestStatus.PROCESSING,
        created_at=now,
        updated_at=now,
    )


def _media_model(prompt_request_id: str) -> MediaModel:
    return MediaModel(
        request_media_id=str(uuid4()),
        prompt_request_id=prompt_request_id,
        content_type='image/png',
        data=b'png-bytes',
        kind=MediaKind.IMAGE,
        created_at=datetime.now(timezone.utc),
    )


def _agent_runtime_config() -> AgentRuntimeConfiguration:
    return AgentRuntimeConfiguration(
        model_spec=LLMModelSpec(
            provider=LLMModelProvider.GEMINI,
            model_name=GeminiModel.GEMINI_3_1_FLASH_LITE,
            temperature=0.2,
            max_tokens=1000,
        ),
        chain_type=ChainType.SIMPLE_CHAIN,
    )


def test_process_prompt_request_returns_json_serializable_dict() -> None:
    prompt_request_model = _prompt_request_model()
    prompt_response_model = PromptResponseModel(
        prompt_request_id=prompt_request_model.prompt_request_id,
        prompt_response_id=str(uuid4()),
        response='Processed prompt: hello',
        created_at=datetime.now(timezone.utc),
    )
    agent_runtime_config = _agent_runtime_config()
    media_model = _media_model(prompt_request_model.prompt_request_id)

    prompt_repository = MagicMock(spec=PromptRepositoryBase)
    prompt_repository.get_prompt_request.return_value = prompt_request_model
    prompt_repository.get_conversation.return_value = ConversationModel(
        conversation_id=prompt_request_model.conversation_id,
        conversation=[],
    )
    prompt_repository.save_prompt_response.return_value = prompt_response_model

    media_repository = MagicMock()
    media_repository.get_media.return_value = [media_model]

    service_container = MagicMock()
    service_container.prompt_repository = prompt_repository
    service_container.media_repository = media_repository
    service_container.redis_client = MagicMock(spec=Redis)
    service_container.tool_registry.get_tools.return_value = []
    service_container.llm_service.generate_agent_response.return_value = (
        prompt_response_model.response
    )

    mock_global_config = MagicMock()
    mock_global_config.orchestrator_agent_runtime_config = 'gemini_simple_chain'

    with (
        patch.object(
            prompt_task.ServiceContainer,
            'get',
            return_value=service_container,
        ),
        patch.object(
            prompt_task,
            'GlobalConfig',
            return_value=mock_global_config,
        ),
        patch.object(
            prompt_task,
            'get_agent_runtime_config',
            return_value=agent_runtime_config,
        ) as mock_get_agent_runtime_config,
        patch.object(
            prompt_task,
            'RuntimeMediaRepository',
            wraps=RuntimeMediaRepository,
        ) as mock_runtime_media_repository_cls,
    ):
        result = prompt_task.process_prompt_request(
            prompt_request_model.prompt_request_id,
        )

    assert result == {
        'prompt_request_id': prompt_response_model.prompt_request_id,
        'conversation_id': prompt_request_model.conversation_id,
    }
    prompt_repository.get_conversation.assert_called_once_with(
        fingerprint_id=prompt_request_model.fingerprint_id,
        conversation_id=prompt_request_model.conversation_id,
    )
    media_repository.get_media.assert_called_once_with(
        prompt_request_model.prompt_request_id,
    )
    mock_runtime_media_repository_cls.from_media_models.assert_called_once_with(
        [media_model],
    )
    prompt_repository.update_prompt_request_status.assert_called_once_with(
        prompt_request_model.prompt_request_id,
        PromptRequestStatus.COMPLETED,
    )
    mock_get_agent_runtime_config.assert_called_once_with('gemini_simple_chain')
    service_container.tool_registry.get_tools.assert_called_once()
    service_container.llm_service.generate_agent_response.assert_called_once()
    call_kwargs = service_container.llm_service.generate_agent_response.call_args.kwargs
    assert call_kwargs['prompt'] == prompt_request_model.prompt
    assert call_kwargs['spec'] == agent_runtime_config.model_spec
    assert call_kwargs['tools'] == []
    assert isinstance(call_kwargs['runtime_media_repository'], RuntimeMediaRepository)
    assert call_kwargs['runtime_media_repository'].ids() == ['image_0']
    assert call_kwargs['prompt_request_id'] == prompt_request_model.prompt_request_id
    assert call_kwargs['fingerprint_id'] == prompt_request_model.fingerprint_id
    assert call_kwargs['conversation'].conversation_id == (
        prompt_request_model.conversation_id
    )
    assert isinstance(
        call_kwargs['streaming_event_update_publisher'],
        RedisStreamingUpdatePublisher,
    )


def test_process_prompt_request_publishes_failed_event_on_llm_error() -> None:
    prompt_request_model = _prompt_request_model()
    agent_runtime_config = _agent_runtime_config()

    prompt_repository = MagicMock(spec=PromptRepositoryBase)
    prompt_repository.get_prompt_request.return_value = prompt_request_model
    prompt_repository.get_conversation.return_value = ConversationModel(
        conversation_id=prompt_request_model.conversation_id,
        conversation=[],
    )

    media_repository = MagicMock()
    media_repository.get_media.return_value = []

    service_container = MagicMock()
    service_container.prompt_repository = prompt_repository
    service_container.media_repository = media_repository
    service_container.tool_registry.get_tools.return_value = []
    service_container.redis_client = MagicMock(spec=Redis)
    service_container.llm_service.generate_agent_response.side_effect = RuntimeError(
        'agent down',
    )

    mock_global_config = MagicMock()
    mock_global_config.orchestrator_agent_runtime_config = 'gemini_simple_chain'

    with (
        patch.object(
            prompt_task.ServiceContainer,
            'get',
            return_value=service_container,
        ),
        patch.object(
            prompt_task,
            'GlobalConfig',
            return_value=mock_global_config,
        ),
        patch.object(
            prompt_task,
            'get_agent_runtime_config',
            return_value=agent_runtime_config,
        ),
        patch.object(
            prompt_task,
            'RuntimeMediaRepository',
            wraps=RuntimeMediaRepository,
        ),
    ):
        with pytest.raises(RuntimeError, match='agent down'):
            prompt_task.process_prompt_request(
                prompt_request_model.prompt_request_id,
            )

    prompt_repository.update_prompt_request_status.assert_called_once_with(
        prompt_request_model.prompt_request_id,
        PromptRequestStatus.FAILED,
    )
    publish_call = prompt_repository.add_prompt_event.call_args
    assert publish_call is not None
    failed_event = publish_call.kwargs['event']
    assert failed_event.event_type == PromptStreamEventType.FAILED
    assert failed_event.message == 'agent down'
