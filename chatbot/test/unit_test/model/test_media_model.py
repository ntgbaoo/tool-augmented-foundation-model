from datetime import datetime, timezone
from uuid import uuid4

import pytest

from chatbot.src.dto.request.media import MediaKind
from chatbot.src.model.media_model import MediaModel


def test_media_model_accepts_valid_uuids() -> None:
    now = datetime.now(timezone.utc)
    model = MediaModel(
        request_media_id=str(uuid4()),
        prompt_request_id=str(uuid4()),
        content_type='image/png',
        data=b'png-bytes',
        kind=MediaKind.IMAGE,
        created_at=now,
    )

    assert model.kind == MediaKind.IMAGE


def test_media_model_rejects_invalid_prompt_request_id() -> None:
    now = datetime.now(timezone.utc)
    with pytest.raises(ValueError, match='Invalid UUID'):
        MediaModel(
            request_media_id=str(uuid4()),
            prompt_request_id='not-a-uuid',
            content_type='image/png',
            data=b'png-bytes',
            kind=MediaKind.IMAGE,
            created_at=now,
        )


def test_media_model_rejects_invalid_request_media_id() -> None:
    now = datetime.now(timezone.utc)
    with pytest.raises(ValueError, match='Invalid UUID'):
        MediaModel(
            request_media_id='not-a-uuid',
            prompt_request_id=str(uuid4()),
            content_type='image/png',
            data=b'png-bytes',
            kind=MediaKind.IMAGE,
            created_at=now,
        )
