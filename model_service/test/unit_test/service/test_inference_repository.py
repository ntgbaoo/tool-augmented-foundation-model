from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from model_service.src.dto.request.inference_request import InferenceRequest
from model_service.src.exception.postgres_exception import PostgresException
from model_service.src.model.inference_model import InferenceRequestStatus
from model_service.src.service.postgres.inference_repository import (
    InferenceRepositoryPostgres,
)

MODEL_ID = 'google/efficientnet-b0'


def _request() -> InferenceRequest:
    return InferenceRequest.model_validate(
        {
            'model_id': MODEL_ID,
            'origin': 'web',
            'model_specific_inference_request': {'s3_key': 'images/cat.jpg'},
        }
    )


def _now() -> datetime:
    return datetime.now(timezone.utc)


def test_initialize_request_returns_stored_model() -> None:
    request_id = uuid4()
    now = _now()
    client = MagicMock()
    client.execute_and_fetch_one.return_value = {
        'inference_request_id': str(request_id),
        'status': 'processing',
        'model_id': MODEL_ID,
        'model_specific_inference_request': {
            'model_id': MODEL_ID,
            's3_key': 'images/cat.jpg',
        },
        'origin': 'web',
        'created_at': now,
        'updated_at': now,
    }
    repository = InferenceRepositoryPostgres(client)

    stored = repository.initialize_request(request_id, _request())

    query = client.execute_and_fetch_one.call_args.kwargs['query']
    assert 'RETURNING' in query
    assert 'status' in query
    assert 'origin' in query
    assert (
        client.execute_and_fetch_one.call_args.kwargs['params']['inference_request_id']
        == request_id
    )
    assert stored.status == InferenceRequestStatus.PROCESSING
    assert stored.origin == 'web'


def test_get_request_raises_when_row_is_missing() -> None:
    client = MagicMock()
    client.execute_and_fetch_one.return_value = None
    repository = InferenceRepositoryPostgres(client)

    with pytest.raises(PostgresException, match='Failed to get inference request'):
        repository.get_request(uuid4())


def test_complete_inference_request_updates_only_matching_request() -> None:
    request_id = uuid4()
    response_id = uuid4()
    now = _now()
    connection = MagicMock()
    client = MagicMock()
    client.transaction.return_value.__enter__.return_value = connection
    client.execute_and_fetch_one.return_value = {
        'inference_response_id': str(response_id),
        'inference_request_id': str(request_id),
        'model_specific_inference_response': {
            'model_id': MODEL_ID,
            'predicted_label': 'tabby',
            'confidence': 0.4,
        },
        'has_failure': False,
        'failure_reason': None,
        'created_at': now,
        'updated_at': now,
    }
    repository = InferenceRepositoryPostgres(client)

    stored = repository.complete_inference_request(
        inference_request_id=request_id,
        status=InferenceRequestStatus.SUCCEED,
        inference_response=None,
        has_failure=False,
    )

    update_sql = client.execute.call_args.kwargs['query']
    insert_sql = client.execute_and_fetch_one.call_args.kwargs['query']
    assert 'WHERE inference_request_id = :inference_request_id' in update_sql
    assert 'public.inference_response' in insert_sql
    assert 'VALUES' in insert_sql
    assert stored.inference_response_id == response_id
    assert client.execute.call_args.kwargs['conn'] is connection
