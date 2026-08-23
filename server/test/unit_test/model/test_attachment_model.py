from datetime import datetime, timezone
from uuid import uuid4

import pytest
from server.src.dto.request.attachment import AttachmentKind
from server.src.model.attachment_model import AttachmentModel


def test_attachment_model_accepts_valid_uuids() -> None:
    now = datetime.now(timezone.utc)
    model = AttachmentModel(
        request_attachment_id=str(uuid4()),
        prompt_request_id=str(uuid4()),
        content_type='image/png',
        data=b'png-bytes',
        kind=AttachmentKind.IMAGE,
        created_at=now,
    )

    assert model.kind == AttachmentKind.IMAGE


def test_attachment_model_rejects_invalid_prompt_request_id() -> None:
    now = datetime.now(timezone.utc)
    with pytest.raises(ValueError, match='Invalid UUID'):
        AttachmentModel(
            request_attachment_id=str(uuid4()),
            prompt_request_id='not-a-uuid',
            content_type='image/png',
            data=b'png-bytes',
            kind=AttachmentKind.IMAGE,
            created_at=now,
        )
