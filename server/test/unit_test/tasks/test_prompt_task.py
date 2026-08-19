from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

from server.src.model.prompt_model import (
    PromptRequestModel,
    PromptRequestStatus,
    PromptResponseModel,
)
from server.src.service.llm.chain.base import ChainType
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


def test_process_prompt_request_returns_json_serializable_dict() -> None:
    prompt_request_model = _prompt_request_model()
    prompt_response_model = PromptResponseModel(
        prompt_request_id=prompt_request_model.prompt_request_id,
        prompt_response_id=str(uuid4()),
        response='Processed prompt: hello',
        created_at=datetime.now(timezone.utc),
    )

    repository = MagicMock()
    repository.get_prompt_request.return_value = prompt_request_model
    repository.save_prompt_response.return_value = prompt_response_model

    service_container = MagicMock()
    service_container.prompt_repository = repository
    service_container.llm_service.generate_response.return_value = (
        prompt_response_model.response
    )

    with patch.object(
        prompt_task.ServiceContainer,
        'get',
        return_value=service_container,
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
    service_container.llm_service.generate_response.assert_called_once()
    call_kwargs = service_container.llm_service.generate_response.call_args.kwargs
    assert call_kwargs['prompt'] == prompt_request_model.prompt
    assert call_kwargs['chain_type'] == ChainType.SIMPLE_CHAIN
