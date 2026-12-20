from pathlib import Path
from unittest.mock import patch

import pytest

from model_service.src.exception.model import (
    InferenceServiceException,
    ModelNotSupportException,
)
from model_service.src.service.model.inference_service import InferenceService
from model_service.src.service.model.model_definition.base import (
    BaseRegisteredModel,
    InferenceRequestBase,
    InferenceResponseBase,
)
from model_service.src.service.s3.s3_client import S3Client

REGISTERED_MODELS = (
    'model_service.src.service.model.inference_service'
    '.DEFAULT_MODEL_REGISTRY.get_registered_model'
)


class FakeResponse(InferenceResponseBase):
    model_id: str = 'fake'


class FakeModel(BaseRegisteredModel):
    s3_client: S3Client
    pretrain_models_path: Path

    @classmethod
    def get_model_id(cls) -> str:
        return 'fake'

    @classmethod
    def get_inference_request_model(cls) -> type[InferenceRequestBase]:
        return InferenceRequestBase

    @classmethod
    def get_inference_response_model(cls) -> type[InferenceResponseBase]:
        return FakeResponse

    def invoke(self, data: InferenceRequestBase) -> FakeResponse:
        return FakeResponse(model_id='fake')


class FailingModel(FakeModel):
    def invoke(self, data: InferenceRequestBase) -> FakeResponse:
        raise RuntimeError('classify failed')


def _service(model_cls: type[BaseRegisteredModel] = FakeModel) -> InferenceService:
    with (
        patch(
            'model_service.src.service.s3.s3_client.boto3.client',
        ),
        patch(
            REGISTERED_MODELS,
            return_value=[model_cls],
        ),
    ):
        return InferenceService(
            s3_client=S3Client(bucket_name='bucket', region_name='us-east-1'),
            pretrain_models_path=Path('/tmp/models'),
        )


def test_invoke_inference_returns_model_prediction() -> None:
    service = _service()

    response = service.invoke_inference(
        'fake',
        InferenceRequestBase(model_id='fake'),
    )

    assert response.model_id == 'fake'


def test_invoke_inference_rejects_unknown_model() -> None:
    service = _service()

    with pytest.raises(ModelNotSupportException, match='not registered'):
        service.invoke_inference('missing', InferenceRequestBase(model_id='missing'))


def test_invoke_inference_wraps_model_errors() -> None:
    service = _service(FailingModel)

    with pytest.raises(InferenceServiceException, match='classify failed'):
        service.invoke_inference('fake', InferenceRequestBase(model_id='fake'))
