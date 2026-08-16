from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from server.src.dto.request.prompt_request import PromptRequest
from server.src.model.prompt_model import PromptRequestStatus
from server.src.service.postgres.prompt_repository import PromptRepositoryPostgres


def _sample_request_row() -> dict:
    now = datetime.now(timezone.utc)
    return {
        'prompt_request_id': str(uuid4()),
        'prompt': 'hello',
        'status': PromptRequestStatus.PROCESSING.value,
        'error_message': None,
        'created_at': now,
        'updated_at': now,
    }


def _sample_response_row(prompt_request_id: str) -> dict:
    return {
        'prompt_request_id': prompt_request_id,
        'prompt_response_id': str(uuid4()),
        'response': 'Processed prompt: hello',
        'created_at': datetime.now(timezone.utc),
    }


@pytest.fixture
def postgres_client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def repository(postgres_client: MagicMock) -> PromptRepositoryPostgres:
    return PromptRepositoryPostgres(postgres_client)


def test_initialize_prompt_request_returns_model(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    row = _sample_request_row()
    postgres_client.execute_and_fetch_one.return_value = row

    model = repository.initialize_prompt_request(PromptRequest(prompt='hello'))

    assert model.prompt_request_id == row['prompt_request_id']
    assert model.prompt == 'hello'
    postgres_client.execute_and_fetch_one.assert_called_once()


def test_initialize_prompt_request_raises_when_insert_returns_no_row(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.execute_and_fetch_one.return_value = None

    with pytest.raises(RuntimeError, match='Failed to initialize prompt request'):
        repository.initialize_prompt_request(PromptRequest(prompt='hello'))


def test_get_prompt_request_returns_model(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    row = _sample_request_row()
    postgres_client.execute_and_fetch_one.return_value = row

    model = repository.get_prompt_request(row['prompt_request_id'])

    assert model.prompt_request_id == row['prompt_request_id']


def test_get_prompt_request_raises_when_row_missing(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.execute_and_fetch_one.return_value = None

    with pytest.raises(RuntimeError, match='Failed to get prompt request'):
        repository.get_prompt_request(str(uuid4()))


def test_save_prompt_response_returns_model(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    prompt_request_id = str(uuid4())
    row = _sample_response_row(prompt_request_id)
    postgres_client.execute_and_fetch_one.return_value = row

    model = repository.save_prompt_response(
        response=row['response'],
        prompt_request_id=prompt_request_id,
    )

    assert model.prompt_response_id == row['prompt_response_id']
    assert model.response == row['response']


def test_save_prompt_response_raises_when_row_missing(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.execute_and_fetch_one.return_value = None

    with pytest.raises(RuntimeError, match='Failed to save prompt response'):
        repository.save_prompt_response(
            response='done',
            prompt_request_id=str(uuid4()),
        )


def test_update_prompt_request_status_executes_update(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    prompt_request_id = str(uuid4())

    repository.update_prompt_request_status(
        prompt_request_id,
        PromptRequestStatus.COMPLETED,
    )

    postgres_client.execute.assert_called_once()
    _, params = postgres_client.execute.call_args.args
    assert params['prompt_request_id'] == prompt_request_id
    assert params['status'] == PromptRequestStatus.COMPLETED
