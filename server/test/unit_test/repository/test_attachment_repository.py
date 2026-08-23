from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from server.src.dto.request.attachment import AttachmentKind, ImageAttachment
from server.src.service.postgres.attachment_repository import (
    AttachmentRepositoryPostgres,
)


def _sample_attachment_row(prompt_request_id: str) -> dict:
    return {
        'request_attachment_id': str(uuid4()),
        'prompt_request_id': prompt_request_id,
        'content_type': 'image/png',
        'data': b'png-bytes',
        'kind': AttachmentKind.IMAGE.value,
        'created_at': datetime.now(timezone.utc),
    }


@pytest.fixture
def postgres_client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def repository(postgres_client: MagicMock) -> AttachmentRepositoryPostgres:
    return AttachmentRepositoryPostgres(postgres_client)


def test_save_attachments_returns_models(
    repository: AttachmentRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    prompt_request_id = str(uuid4())
    row = _sample_attachment_row(prompt_request_id)
    postgres_client.executemany_and_fetch_all.return_value = [row]
    attachment = ImageAttachment(content_type='image/png', data=b'png-bytes')

    models = repository.save_attachments([attachment], prompt_request_id)

    assert len(models) == 1
    assert models[0].prompt_request_id == prompt_request_id
    assert models[0].kind == AttachmentKind.IMAGE
    _, params_list = postgres_client.executemany_and_fetch_all.call_args.args
    assert params_list[0]['prompt_request_id'] == prompt_request_id
    assert params_list[0]['kind'] == AttachmentKind.IMAGE.value


def test_save_attachments_returns_empty_list_when_no_attachments(
    repository: AttachmentRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.executemany_and_fetch_all.return_value = []

    models = repository.save_attachments([], str(uuid4()))

    assert models == []
    postgres_client.executemany_and_fetch_all.assert_called_once()
    _, params_list = postgres_client.executemany_and_fetch_all.call_args.args
    assert params_list == []


def test_get_attachments_returns_models(
    repository: AttachmentRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    prompt_request_id = str(uuid4())
    row = _sample_attachment_row(prompt_request_id)
    postgres_client.execute_and_fetch_all.return_value = [row]

    models = repository.get_attachments(prompt_request_id)

    assert len(models) == 1
    assert models[0].prompt_request_id == prompt_request_id
    _, params = postgres_client.execute_and_fetch_all.call_args.args
    assert params['prompt_request_id'] == prompt_request_id


def test_get_attachments_returns_empty_list_when_none_found(
    repository: AttachmentRepositoryPostgres,
    postgres_client: MagicMock,
) -> None:
    postgres_client.execute_and_fetch_all.return_value = []

    models = repository.get_attachments(str(uuid4()))

    assert models == []
