from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

from server.src.model.prompt_model import (
    PromptRequestModel,
    PromptRequestStatus,
    PromptResponseModel,
)
from server.src.service.llm.chain.base import ChainType
from server.src.service.llm.config.register import AgentRuntimeConfiguration
from server.src.service.llm.model.model_hyperparameters import (
    GeminiModel,
    ModelProvider,
    ModelSpec,
)
from server.src.tasks import prompt_task


def _prompt_request_model() -> PromptRequestModel:
    now = datetime.now(timezone.utc)
    return PromptRequestModel(
        prompt_request_id=str(uuid4()),
        prompt='hello',
        status=PromptRequestStatus.PROCESSING,
        created_at=now,
        updated_at=now,
    )


def _agent_runtime_config() -> AgentRuntimeConfiguration:
    return AgentRuntimeConfiguration(
        model_spec=ModelSpec(
            provider=ModelProvider.GEMINI,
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

    repository = MagicMock()
    repository.get_prompt_request.return_value = prompt_request_model
    repository.save_prompt_response.return_value = prompt_response_model

    service_container = MagicMock()
    service_container.prompt_repository = repository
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
    ):
        result = prompt_task.process_prompt_request(
            prompt_request_model.prompt_request_id,
        )

    assert result == {
        'prompt_request_id': prompt_response_model.prompt_request_id,
        'prompt_response_id': prompt_response_model.prompt_response_id,
        'result': prompt_response_model.response,
    }
    repository.update_prompt_request_status.assert_called_once_with(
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
