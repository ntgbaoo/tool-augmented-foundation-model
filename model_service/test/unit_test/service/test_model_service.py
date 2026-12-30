from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from model_service.src.dto.request.finetune_request import FinetuneRequest
from model_service.src.exception.model import (
    ModelNotSupportException,
    ModelServiceException,
)
from model_service.src.service.model.model_definition.base import (
    BaseRegisteredModel,
    FinetuneRequestBase,
    FinetuneResponseBase,
    InferenceRequestBase,
    InferenceResponseBase,
)
from model_service.src.service.model.model_service import ModelService
from model_service.src.service.model.s3_model_weight_resolver import (
    S3ModelWeightResolver,
)
from model_service.src.service.s3.s3_client import S3Client
from model_service.src.service.sagemaker.sagemaker_client import SageMakerClient
from model_service.src.service.sagemaker.sagemaker_model import (
    SageMakerTrainingJobConfig,
)

REGISTERED_MODELS = (
    'model_service.src.service.model.model_service'
    '.DEFAULT_MODEL_REGISTRY.get_registered_model'
)


def _training_config() -> SageMakerTrainingJobConfig:
    return SageMakerTrainingJobConfig(
        training_image='image',
        dataset_s3_key='dataset',
        model_s3_key='model',
        instance_type='ml.g4dn.xlarge',
        instance_count=1,
        volume_size_in_gb=30,
        max_runtime_in_seconds=3600,
        use_spot=False,
    )


class FakeResponse(InferenceResponseBase):
    model_id: str = 'fake'


class FakeFinetuneRequest(FinetuneRequestBase):
    model_id: str = 'fake'


class FakeFinetuneResponse(FinetuneResponseBase):
    model_id: str = 'fake'


class FakeModel(BaseRegisteredModel):
    s3_client: S3Client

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


_LAST_FINETUNE_REQUEST: FinetuneRequestBase | None = None


class FakeFinetuneModel(BaseRegisteredModel):
    s3_client: S3Client

    @classmethod
    def get_model_id(cls) -> str:
        return 'fake'

    @classmethod
    def get_sagemaker_finetune_script_path(cls) -> Path:
        return Path('sagemaker_finetune.py')

    @classmethod
    def get_finetune_request_model(cls) -> type[FakeFinetuneRequest]:
        return FakeFinetuneRequest

    @classmethod
    def get_finetune_response_model(cls) -> type[FakeFinetuneResponse]:
        return FakeFinetuneResponse

    def finetune(self, data: FinetuneRequestBase) -> FakeFinetuneResponse:
        global _LAST_FINETUNE_REQUEST
        _LAST_FINETUNE_REQUEST = data
        return FakeFinetuneResponse(model_id='fake', job_name=data.job_name)


class FailingFinetuneModel(FakeFinetuneModel):
    def finetune(self, data: FinetuneRequestBase) -> FakeFinetuneResponse:
        raise RuntimeError('finetune failed')


class MissingFieldModel(FakeModel):
    missing_dependency: str


def _service(
    model_cls: type[BaseRegisteredModel] = FakeModel,
    finetune_configs_path: Path | None = None,
) -> ModelService:
    with (
        patch(
            'model_service.src.service.s3.s3_client.boto3.client',
        ),
        patch(
            REGISTERED_MODELS,
            return_value=[model_cls],
        ),
    ):
        kwargs: dict[str, object] = {
            's3_client': S3Client(bucket_name='bucket', region_name='us-east-1'),
            'sagemaker_client': MagicMock(spec=SageMakerClient),
            'root_s3_sagemaker_submit_directory': 's3://bucket/submit',
            's3_model_weight_resolver': MagicMock(spec=S3ModelWeightResolver),
        }
        if finetune_configs_path is not None:
            kwargs['finetune_configs_path'] = finetune_configs_path
        return ModelService(**kwargs)


def _finetune_request() -> FinetuneRequest:
    return FinetuneRequest.model_construct(
        model_id='fake',
        yaml=None,
        model_specific_finetune_request=FakeFinetuneRequest(
            model_id='fake',
            model_package_group='fake-group',
            job_name='demo job',
            hyperparameters={'epochs': 1},
            sagemaker_training_job_config=_training_config(),
        ),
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

    with pytest.raises(ModelServiceException, match='classify failed'):
        service.invoke_inference('fake', InferenceRequestBase(model_id='fake'))


def test_model_service_rejects_missing_model_fields() -> None:
    with pytest.raises(ModelServiceException, match='Missing field'):
        _service(MissingFieldModel)


def test_finetune_start_uses_model_specific_request() -> None:
    global _LAST_FINETUNE_REQUEST
    _LAST_FINETUNE_REQUEST = None
    service = _service(FakeFinetuneModel)

    response = service.finetune_start(_finetune_request())

    assert response.model_id == 'fake'
    assert response.job_name.startswith('demo-job-')
    assert _LAST_FINETUNE_REQUEST is not None
    assert _LAST_FINETUNE_REQUEST.job_name == response.job_name


def test_finetune_start_loads_yaml_config(tmp_path: Path) -> None:
    global _LAST_FINETUNE_REQUEST
    _LAST_FINETUNE_REQUEST = None
    config_path = tmp_path / 'demo.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'model_id: fake',
                'model_package_group: fake-group',
                'job_name: yaml-job',
                'hyperparameters:',
                '  epochs: 2',
                'sagemaker_training_job_config:',
                '  training_image: image',
                '  dataset_s3_key: dataset',
                '  model_s3_key: model',
                '  instance_type: ml.g4dn.xlarge',
                '  instance_count: 1',
                '  volume_size_in_gb: 30',
                '  max_runtime_in_seconds: 3600',
                '  use_spot: false',
            ]
        ),
        encoding='utf-8',
    )
    service = _service(FakeFinetuneModel, finetune_configs_path=tmp_path)

    response = service.finetune_start(
        FinetuneRequest.model_validate({'model_id': 'fake', 'yaml': 'demo'})
    )

    assert response.job_name.startswith('yaml-job-')
    assert _LAST_FINETUNE_REQUEST is not None
    assert _LAST_FINETUNE_REQUEST.hyperparameters == {'epochs': 2}


def test_finetune_start_rejects_unknown_model() -> None:
    service = _service(FakeFinetuneModel)

    with pytest.raises(ModelNotSupportException, match='not registered'):
        service.finetune_start(
            FinetuneRequest.model_validate({'model_id': 'missing', 'yaml': 'demo'})
        )


def test_finetune_start_rejects_yaml_model_id_mismatch(tmp_path: Path) -> None:
    config_path = tmp_path / 'demo.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'model_id: other',
                'model_package_group: fake-group',
                'job_name: yaml-job',
                'sagemaker_training_job_config:',
                '  training_image: image',
                '  dataset_s3_key: dataset',
                '  model_s3_key: model',
                '  instance_type: ml.g4dn.xlarge',
                '  instance_count: 1',
                '  volume_size_in_gb: 30',
                '  max_runtime_in_seconds: 3600',
                '  use_spot: false',
            ]
        ),
        encoding='utf-8',
    )
    service = _service(FakeFinetuneModel, finetune_configs_path=tmp_path)

    with pytest.raises(ModelServiceException, match='does not match'):
        service.finetune_start(
            FinetuneRequest.model_validate({'model_id': 'fake', 'yaml': 'demo'})
        )


def test_finetune_start_rejects_unsafe_or_missing_yaml(tmp_path: Path) -> None:
    service = _service(FakeFinetuneModel, finetune_configs_path=tmp_path)

    with pytest.raises(ModelServiceException, match='Invalid finetune YAML name'):
        service.finetune_start(
            FinetuneRequest.model_validate(
                {'model_id': 'fake', 'yaml': '../secret.yaml'}
            )
        )

    with pytest.raises(ModelServiceException, match='Finetune YAML not found'):
        service.finetune_start(
            FinetuneRequest.model_validate({'model_id': 'fake', 'yaml': 'missing'})
        )


def test_finetune_start_wraps_model_errors() -> None:
    service = _service(FailingFinetuneModel)

    with pytest.raises(ModelServiceException, match='finetune failed'):
        service.finetune_start(_finetune_request())


def test_unique_training_job_name_sanitizes_and_truncates() -> None:
    sanitized = ModelService._unique_training_job_name('My Job!')
    empty = ModelService._unique_training_job_name('@@@')
    truncated = ModelService._unique_training_job_name('a' * 80)

    assert sanitized.startswith('My-Job-')
    assert empty.startswith('finetune-')
    assert len(truncated) <= 63
