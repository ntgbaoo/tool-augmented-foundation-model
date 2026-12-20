import json
from pathlib import Path
from uuid import uuid4

import boto3
import httpx
import pytest

from model_service.src.global_config import GlobalConfig
from model_service.src.model.inference_model import InferenceRequestStatus
from model_service.src.service.postgres.postgres_client import PostgresClient

INFERENCE_TIMEOUT_SECONDS = 300
INTEGRATION_S3_PREFIX = 'model-service-integration-test'
_CONTENT_TYPES = {
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.png': 'image/png',
    '.webp': 'image/webp',
}


class InferenceIntegration:
    """Calls the local inference API and checks the stored rows.

    One happy path per model. Pass ``local_artifact`` when the model reads an
    S3 object; the file is uploaded and its key is sent as ``s3_key``.
    """

    def __init__(
        self,
        http: httpx.Client,
        postgres: PostgresClient,
        config: GlobalConfig,
    ) -> None:
        self._http = http
        self._postgres = postgres
        self._config = config
        self._s3 = boto3.client('s3', region_name=config.aws_region_name)

    def run_happy_path(
        self,
        *,
        model_id: str,
        origin: str = 'integration_test',
        local_artifact: Path | None = None,
        request_body: dict | None = None,
    ) -> dict:
        """Upload an optional artifact, call ``POST /inference``, and check the DB."""
        nested = {'model_id': model_id, **(request_body or {})}
        if local_artifact is not None:
            nested['s3_key'] = self._upload(local_artifact)

        response = self._http.post(
            '/inference',
            json={
                'model_id': model_id,
                'origin': origin,
                'model_specific_inference_request': nested,
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        prediction = body['model_specific_inference_response']
        assert prediction['model_id'] == model_id
        self._assert_persisted(
            model_id=model_id,
            origin=origin,
            nested=nested,
            prediction=prediction,
        )
        return prediction

    def _upload(self, path: Path) -> str:
        key = f'{INTEGRATION_S3_PREFIX}/{uuid4()}/image_0'
        content_type = _CONTENT_TYPES.get(
            path.suffix.lower(), 'application/octet-stream'
        )
        self._s3.put_object(
            Bucket=self._config.s3_bucket_name,
            Key=key,
            Body=path.read_bytes(),
            ContentType=content_type,
        )
        return key

    def _assert_persisted(
        self,
        *,
        model_id: str,
        origin: str,
        nested: dict,
        prediction: dict,
    ) -> None:
        request_row = self._postgres.execute_and_fetch_one(
            query="""
            SELECT inference_request_id,
                   status,
                   model_id,
                   model_specific_inference_request,
                   origin
              FROM public.inference_request
             WHERE model_id = :model_id
               AND origin = :origin
               AND model_specific_inference_request = CAST(:payload AS jsonb)
             ORDER BY created_at DESC
             LIMIT 1
            """,
            params={
                'model_id': model_id,
                'origin': origin,
                'payload': json.dumps(nested),
            },
        )
        assert request_row is not None, nested
        assert request_row['status'] == InferenceRequestStatus.SUCCEED
        assert request_row['model_id'] == model_id
        assert request_row['origin'] == origin
        assert _as_json(request_row['model_specific_inference_request']) == nested

        response_row = self._postgres.execute_and_fetch_one(
            query="""
            SELECT inference_request_id,
                   model_specific_inference_response,
                   has_failure,
                   failure_reason
              FROM public.inference_response
             WHERE inference_request_id = :inference_request_id
            """,
            params={'inference_request_id': request_row['inference_request_id']},
        )
        assert response_row is not None, request_row['inference_request_id']
        assert response_row['has_failure'] is False
        assert response_row['failure_reason'] is None
        _assert_same_payload(
            _as_json(response_row['model_specific_inference_response']),
            prediction,
        )


def _as_json(value: object) -> dict:
    if isinstance(value, str):
        loaded = json.loads(value)
        assert isinstance(loaded, dict)
        return loaded
    assert isinstance(value, dict)
    return value


def _assert_same_payload(actual: dict, expected: dict) -> None:
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, float):
            assert actual[key] == pytest.approx(value)
        else:
            assert actual[key] == value
