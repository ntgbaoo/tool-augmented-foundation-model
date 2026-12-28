import json
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException, status

from model_service.src.controller.finetune_controller import FinetuneController
from model_service.src.dto.request.finetune_request import FinetuneRequest
from model_service.src.service.model.model_definition.efficientnet.EfficientNet import (
    EfficientNetFinetuneResponse,
)

MODEL_ID = 'google/efficientnet-b0'


def _request() -> FinetuneRequest:
    return FinetuneRequest.model_validate(
        {
            'model_id': MODEL_ID,
            'yaml': 'efficientnet-b0-default',
        }
    )


def test_handle_returns_accepted_job() -> None:
    model_service = MagicMock()
    model_service.finetune_start.return_value = EfficientNetFinetuneResponse(
        model_id=MODEL_ID,
        job_name='job-1',
    )
    controller = FinetuneController(model_service, api_token='secret')

    response = controller.handle(_request(), authorization='Bearer secret')

    assert controller.path == '/finetune'
    assert controller.methods == ['POST']
    assert response.status_code == status.HTTP_202_ACCEPTED
    assert json.loads(response.body) == {
        'model_id': MODEL_ID,
        'job_name': 'job-1',
    }
    model_service.finetune_start.assert_called_once()


def test_handle_rejects_missing_token_configuration() -> None:
    controller = FinetuneController(MagicMock(), api_token='')

    with pytest.raises(HTTPException) as exc:
        controller.handle(_request(), authorization='Bearer secret')

    assert exc.value.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR


def test_handle_rejects_missing_or_invalid_bearer_token() -> None:
    controller = FinetuneController(MagicMock(), api_token='secret')

    with pytest.raises(HTTPException) as missing:
        controller.handle(_request(), authorization=None)
    with pytest.raises(HTTPException) as invalid:
        controller.handle(_request(), authorization='Bearer other')

    assert missing.value.status_code == status.HTTP_401_UNAUTHORIZED
    assert invalid.value.status_code == status.HTTP_401_UNAUTHORIZED
