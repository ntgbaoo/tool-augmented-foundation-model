import pytest
from pydantic import ValidationError

from model_service.src.dto.request.finetune_request import FinetuneRequest

MODEL_ID = 'google/efficientnet-b0'


def _body() -> dict[str, object]:
    return {
        'model_id': MODEL_ID,
        'model_package_group': 'tafm-efficientnet-b0',
        'job_name': 'job',
        'sagemaker_training_job_config': {
            'training_image': 'image',
            'dataset_s3_key': 'dataset',
            'model_s3_key': 'model',
            'instance_type': 'ml.g4dn.xlarge',
            'instance_count': 1,
            'volume_size_in_gb': 30,
            'max_runtime_in_seconds': 3600,
            'use_spot': False,
        },
    }


def test_finetune_request_accepts_yaml_or_model_body() -> None:
    yaml_request = FinetuneRequest.model_validate(
        {'model_id': MODEL_ID, 'yaml': 'efficientnet-b0-default'}
    )
    body_request = FinetuneRequest.model_validate(
        {
            'model_id': MODEL_ID,
            'model_specific_finetune_request': _body(),
        }
    )

    assert yaml_request.yaml == 'efficientnet-b0-default'
    assert body_request.model_specific_finetune_request is not None
    assert body_request.model_specific_finetune_request.job_name == 'job'


def test_finetune_request_requires_exactly_one_source() -> None:
    with pytest.raises(ValidationError):
        FinetuneRequest.model_validate({'model_id': MODEL_ID})

    with pytest.raises(ValidationError):
        FinetuneRequest.model_validate(
            {
                'model_id': MODEL_ID,
                'yaml': 'efficientnet-b0-default',
                'model_specific_finetune_request': _body(),
            }
        )


def test_finetune_request_rejects_mismatched_model_ids() -> None:
    with pytest.raises(ValidationError):
        FinetuneRequest.model_validate(
            {
                'model_id': 'other-model',
                'model_specific_finetune_request': _body(),
            }
        )
