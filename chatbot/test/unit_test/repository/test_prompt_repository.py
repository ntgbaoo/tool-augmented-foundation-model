from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from chatbot.src.dto.request.media import ImageMedia, MediaKind
from chatbot.src.dto.request.prompt_request import PromptRequest
from chatbot.src.dto.response.prompt_streaming_response import (
    PromptStreamEventType,
    ResponseDeltaEvent,
)
from chatbot.src.exception.postgres_exception import PostgresException
from chatbot.src.exception.prompt_exception import ConversationNotOwnedException
from chatbot.src.model.prompt_model import PromptRequestStatus
from chatbot.src.service.postgres.prompt_repository import PromptRepositoryPostgres


def _sample_request_row() -> dict:
    now = datetime.now(timezone.utc)
    return {
        'fingerprint_id': 'fp-1',
        'prompt_request_id': str(uuid4()),
        'conversation_id': str(uuid4()),
        'prompt': 'hello',
        'status': PromptRequestStatus.PROCESSING.value,
        'error_message': None,
        'created_at': now,
        'updated_at': now,
    }


def _sample_media_row(prompt_request_id: str) -> dict:
    return {
        'request_media_id': str(uuid4()),
        'prompt_request_id': prompt_request_id,
        'content_type': 'image/png',
        'data': b'png-bytes',
        'kind': MediaKind.IMAGE.value,
        'created_at': datetime.now(timezone.utc),
    }


def _sample_event_row(prompt_request_id: str) -> dict:
    return {
        'prompt_request_id': prompt_request_id,
        'seq': 1,
        'event': {
            'event_type': PromptStreamEventType.RESPONSE_DELTA.value,
            'response_delta': 'hello',
        },
        'created_at': datetime.now(timezone.utc),
    }


def _sample_response_row(prompt_request_id: str) -> dict:
    return {
        'prompt_request_id': prompt_request_id,
        'prompt_response_id': str(uuid4()),
        'response': 'Processed prompt: hello',
        'created_at': datetime.now(timezone.utc),
    }


def _setup_transaction(postgres_client: MagicMock) -> MagicMock:
    mock_conn = MagicMock()
    postgres_client.transaction.return_value.__enter__.return_value = mock_conn
    postgres_client.transaction.return_value.__exit__.return_value = False
    return mock_conn


@pytest.fixture
def postgres_client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def repository(postgres_client: MagicMock) -> PromptRepositoryPostgres:
    return PromptRepositoryPostgres(postgres_client)


def test_initialize_prompt_request_returns_model_and_empty_media(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    row = _sample_request_row()
    _setup_transaction(postgres_client)
    postgres_client.execute_and_fetch_one_on.return_value = row

    prompt_model, media = repository.initialize_prompt_request(
        PromptRequest(prompt='hello', fingerprint_id='fp-1'),
    )

    assert prompt_model.prompt_request_id == row['prompt_request_id']
    assert prompt_model.prompt == 'hello'
    assert media == []
    postgres_client.transaction.assert_called_once()
    postgres_client.execute_and_fetch_one_on.assert_called_once()
    _, _, params = postgres_client.execute_and_fetch_one_on.call_args.args
    assert params == {'prompt': 'hello', 'fingerprint_id': 'fp-1'}
    postgres_client.executemany_and_fetch_all_on.assert_not_called()


def test_initialize_prompt_request_returns_media(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    row = _sample_request_row()
    media_row = _sample_media_row(row['prompt_request_id'])
    _setup_transaction(postgres_client)
    postgres_client.execute_and_fetch_one_on.return_value = row
    postgres_client.executemany_and_fetch_all_on.return_value = [media_row]
    image = ImageMedia(content_type='image/png', data=b'png-bytes')

    prompt_model, media = repository.initialize_prompt_request(
        PromptRequest(prompt='hello', fingerprint_id='fp-1', media=[image]),
    )

    assert prompt_model.prompt_request_id == row['prompt_request_id']
    assert len(media) == 1
    assert media[0].prompt_request_id == row['prompt_request_id']
    postgres_client.executemany_and_fetch_all_on.assert_called_once()
    _, _, params_list = postgres_client.executemany_and_fetch_all_on.call_args.args
    assert params_list[0]['prompt_request_id'] == row['prompt_request_id']
    assert params_list[0]['kind'] == MediaKind.IMAGE.value


def test_initialize_prompt_request_raises_when_insert_returns_no_row(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    _setup_transaction(postgres_client)
    postgres_client.execute_and_fetch_one_on.return_value = None

    with pytest.raises(PostgresException, match='Failed to initialize prompt request'):
        repository.initialize_prompt_request(
            PromptRequest(prompt='hello', fingerprint_id='fp-1'),
        )


def test_get_prompt_request_returns_model(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    row = _sample_request_row()
    postgres_client.execute_and_fetch_one.return_value = row

    model = repository.get_prompt_request(row['prompt_request_id'])

    assert model.prompt_request_id == row['prompt_request_id']
    assert model.fingerprint_id == row['fingerprint_id']
    assert model.conversation_id == row['conversation_id']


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


def test_add_prompt_event_returns_model_with_seq(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    prompt_request_id = str(uuid4())
    now = datetime.now(timezone.utc)
    postgres_client.execute_and_fetch_one.return_value = {
        'created_at': now,
        'seq': 2,
    }
    event = ResponseDeltaEvent(
        event_type=PromptStreamEventType.RESPONSE_DELTA,
        response_delta='chunk',
    )

    model = repository.add_prompt_event(
        prompt_request_id=prompt_request_id,
        event=event,
    )

    assert model.prompt_request_id == prompt_request_id
    assert model.seq == 2
    assert model.event == event
    assert model.created_at == now


def test_add_prompt_event_raises_when_insert_returns_no_row(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.execute_and_fetch_one.return_value = None
    event = ResponseDeltaEvent(
        event_type=PromptStreamEventType.RESPONSE_DELTA,
        response_delta='chunk',
    )

    with pytest.raises(RuntimeError, match='Failed to persist prompt event'):
        repository.add_prompt_event(
            prompt_request_id=str(uuid4()),
            event=event,
        )


def test_get_all_prompt_events_returns_models(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    prompt_request_id = str(uuid4())
    row = _sample_event_row(prompt_request_id)
    postgres_client.execute_and_fetch_all.return_value = [row]

    models = repository.get_all_prompt_events(prompt_request_id)

    assert len(models) == 1
    assert models[0].seq == row['seq']
    assert models[0].event.response_delta == 'hello'


def test_get_all_prompt_events_raises_postgres_exception_when_rows_missing(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.execute_and_fetch_all.return_value = None

    with pytest.raises(PostgresException, match='Failed to load prompt events'):
        repository.get_all_prompt_events(str(uuid4()))


def test_initialize_prompt_request_reuses_owned_conversation(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    row = _sample_request_row()
    conversation_id = row['conversation_id']
    _setup_transaction(postgres_client)
    postgres_client.execute_and_fetch_one_on.side_effect = [
        {'prompt_request_id': str(uuid4())},
        row,
    ]

    prompt_model, media = repository.initialize_prompt_request(
        PromptRequest(
            prompt='hello',
            fingerprint_id='fp-1',
            conversation_id=conversation_id,
        ),
    )

    assert prompt_model.conversation_id == conversation_id
    assert media == []
    assert postgres_client.execute_and_fetch_one_on.call_count == 2
    ownership_params = postgres_client.execute_and_fetch_one_on.call_args_list[0].args[
        2
    ]
    insert_params = postgres_client.execute_and_fetch_one_on.call_args_list[1].args[2]
    assert ownership_params == {
        'conversation_id': conversation_id,
        'fingerprint_id': 'fp-1',
    }
    assert insert_params == {
        'prompt': 'hello',
        'fingerprint_id': 'fp-1',
        'conversation_id': conversation_id,
    }


def test_initialize_prompt_request_rejects_unowned_conversation(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    conversation_id = str(uuid4())
    _setup_transaction(postgres_client)
    postgres_client.execute_and_fetch_one_on.return_value = None

    with pytest.raises(ConversationNotOwnedException):
        repository.initialize_prompt_request(
            PromptRequest(
                prompt='hello',
                fingerprint_id='fp-1',
                conversation_id=conversation_id,
            ),
        )

    postgres_client.execute_and_fetch_one_on.assert_called_once()


def test_get_conversation_returns_completed_pairs(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    request_row = _sample_request_row()
    request_row['status'] = PromptRequestStatus.COMPLETED.value
    conversation_id = request_row['conversation_id']
    response_id = str(uuid4())
    postgres_client.execute_and_fetch_all.return_value = [
        {
            **request_row,
            'req_created_at': request_row['created_at'],
            'response': 'done',
            'prompt_response_id': response_id,
            'res_created_at': request_row['created_at'],
        },
    ]

    model = repository.get_conversation('fp-1', conversation_id)

    assert model.conversation_id == conversation_id
    assert len(model.conversation) == 1
    assert model.conversation[0].index == 0
    assert model.conversation[0].request.prompt == 'hello'
    assert model.conversation[0].response.response == 'done'


def test_get_conversation_returns_empty_when_no_completed_pairs(
    repository: PromptRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    conversation_id = str(uuid4())
    postgres_client.execute_and_fetch_all.return_value = []

    model = repository.get_conversation('fp-1', conversation_id)

    assert model.conversation_id == conversation_id
    assert model.conversation == []
