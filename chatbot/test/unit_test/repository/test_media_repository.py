from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from chatbot.src.dto.request.media import ImageMedia, MediaKind
from chatbot.src.service.postgres.media_repository import (
    MediaRepositoryPostgres,
)


def _sample_media_row(prompt_request_id: str) -> dict:
    return {
        'request_media_id': str(uuid4()),
        'prompt_request_id': prompt_request_id,
        'content_type': 'image/png',
        'data': b'png-bytes',
        'kind': MediaKind.IMAGE.value,
        'created_at': datetime.now(timezone.utc),
    }


@pytest.fixture
def postgres_client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def repository(postgres_client: MagicMock) -> MediaRepositoryPostgres:
    return MediaRepositoryPostgres(postgres_client)


def test_save_media_returns_models(
    repository: MediaRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    prompt_request_id = str(uuid4())
    row = _sample_media_row(prompt_request_id)
    postgres_client.executemany_and_fetch_all.return_value = [row]
    media = ImageMedia(content_type='image/png', data=b'png-bytes')

    models = repository.save_media([media], prompt_request_id)

    assert len(models) == 1
    assert models[0].prompt_request_id == prompt_request_id
    assert models[0].kind == MediaKind.IMAGE
    _, params_list = postgres_client.executemany_and_fetch_all.call_args.args
    assert params_list[0]['prompt_request_id'] == prompt_request_id
    assert params_list[0]['kind'] == MediaKind.IMAGE.value


def test_save_media_returns_empty_list_when_no_media(
    repository: MediaRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.executemany_and_fetch_all.return_value = []

    models = repository.save_media([], str(uuid4()))

    assert models == []
    postgres_client.executemany_and_fetch_all.assert_called_once()
    _, params_list = postgres_client.executemany_and_fetch_all.call_args.args
    assert params_list == []


def test_get_media_returns_models(
    repository: MediaRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    prompt_request_id = str(uuid4())
    row = _sample_media_row(prompt_request_id)
    postgres_client.execute_and_fetch_all.return_value = [row]

    models = repository.get_media(prompt_request_id)

    assert len(models) == 1
    assert models[0].prompt_request_id == prompt_request_id
    _, params = postgres_client.execute_and_fetch_all.call_args.args
    assert params['prompt_request_id'] == prompt_request_id


def test_get_media_returns_empty_list_when_none_found(
    repository: MediaRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.execute_and_fetch_all.return_value = []

    models = repository.get_media(str(uuid4()))

    assert models == []
