from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from model_service.src.exception.aws_exception import SageMakerException
from model_service.src.service.sagemaker.sagemaker_client import SageMakerClient
from model_service.src.service.sagemaker.sagemaker_model import (
    SageMakerModelApprovalStatus,
    SageMakerModelPackageStatus,
    SageMakerSortCriteria,
    SageMakerTrainingJobConfig,
)


@pytest.fixture
def sagemaker_client() -> tuple[SageMakerClient, MagicMock]:
    boto_client = MagicMock()
    with patch(
        'model_service.src.service.sagemaker.sagemaker_client.boto3.client',
        return_value=boto_client,
    ):
        client = SageMakerClient(
            sagemaker_role_arn='arn:aws:iam::123:role/train',
            root_s3_sagemaker_submit_directory='s3://bucket/submit/',
            root_s3_dataset='s3://bucket/datasets/',
            root_s3_model_registry='s3://bucket/models/',
            root_s3_output='s3://bucket/output/',
            region_name='us-east-1',
        )
    return client, boto_client


def _training_config(**overrides: object) -> SageMakerTrainingJobConfig:
    payload: dict[str, object] = {
        'training_image': 'image',
        'dataset_s3_key': 'efficientnet/run-12',
        'model_s3_key': 'google/efficientnet-b0',
        'instance_type': 'ml.g4dn.xlarge',
        'instance_count': 1,
        'volume_size_in_gb': 30,
        'max_runtime_in_seconds': 100,
        'use_spot': False,
    }
    payload.update(overrides)
    return SageMakerTrainingJobConfig.model_validate(payload)


def _package_summary(status: str = 'Completed') -> dict[str, object]:
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    return {
        'ModelPackageArn': 'arn:aws:sagemaker:us-east-1:123:model-package/demo/1',
        'CreationTime': now,
        'LastModifiedTime': now,
        'ModelPackageStatus': status,
    }


def test_list_model_packages_filters_by_status(
    sagemaker_client: tuple[SageMakerClient, MagicMock],
) -> None:
    client, boto_client = sagemaker_client
    boto_client.list_model_packages.return_value = {
        'ModelPackageSummaryList': [
            _package_summary('Completed'),
            _package_summary('Pending'),
        ]
    }

    response = client.list_model_packages(
        model_package_group_name='google-efficientnet-b0',
        model_approval_status=SageMakerModelApprovalStatus.APPROVED,
        model_package_status=SageMakerModelPackageStatus.COMPLETED,
        sort_by=SageMakerSortCriteria.CREATION_TIME,
        max_results=1,
        next_token='token',
    )

    assert len(response.model_package_summary_list) == 1
    boto_client.list_model_packages.assert_called_once()
    request = boto_client.list_model_packages.call_args.kwargs
    assert request['NextToken'] == 'token'
    assert request['MaxResults'] == 100


def test_list_model_packages_returns_empty_when_group_is_missing(
    sagemaker_client: tuple[SageMakerClient, MagicMock],
) -> None:
    client, boto_client = sagemaker_client
    boto_client.list_model_packages.side_effect = ClientError(
        {
            'Error': {
                'Code': 'ValidationException',
                'Message': 'Could not find model package group',
            }
        },
        'ListModelPackages',
    )

    response = client.list_model_packages(
        model_package_group_name='missing',
        model_approval_status=SageMakerModelApprovalStatus.APPROVED,
        model_package_status=SageMakerModelPackageStatus.COMPLETED,
        sort_by=SageMakerSortCriteria.CREATION_TIME,
    )

    assert response.model_package_summary_list == []


def test_list_model_packages_rejects_invalid_payload(
    sagemaker_client: tuple[SageMakerClient, MagicMock],
) -> None:
    client, boto_client = sagemaker_client
    boto_client.list_model_packages.return_value = {
        'ModelPackageSummaryList': [{'ModelPackageStatus': 'Completed'}]
    }

    with pytest.raises(SageMakerException, match='Failed to validate'):
        client.list_model_packages(
            model_package_group_name='google-efficientnet-b0',
            model_approval_status=SageMakerModelApprovalStatus.APPROVED,
            model_package_status=SageMakerModelPackageStatus.COMPLETED,
            sort_by=SageMakerSortCriteria.CREATION_TIME,
        )


def test_get_model_s3_key_reads_model_data_url(
    sagemaker_client: tuple[SageMakerClient, MagicMock],
) -> None:
    client, boto_client = sagemaker_client
    boto_client.describe_model_package.return_value = {
        'InferenceSpecification': {
            'Containers': [{'ModelDataUrl': 's3://bucket/models/demo/model.tar.gz'}]
        }
    }

    assert client.get_model_s3_key('package') == 'models/demo/model.tar.gz'


def test_get_model_s3_key_reads_model_data_source_and_https(
    sagemaker_client: tuple[SageMakerClient, MagicMock],
) -> None:
    client, boto_client = sagemaker_client
    boto_client.describe_model_package.return_value = {
        'InferenceSpecification': {
            'Containers': [
                {
                    'ModelDataSource': {
                        'S3DataSource': {
                            'S3Uri': (
                                'https://bucket.s3.us-east-1.amazonaws.com/models/demo'
                            )
                        }
                    }
                }
            ]
        }
    }

    assert client.get_model_s3_key('package') == 'models/demo'


def test_get_model_s3_key_rejects_missing_or_unsupported_uri(
    sagemaker_client: tuple[SageMakerClient, MagicMock],
) -> None:
    client, boto_client = sagemaker_client
    boto_client.describe_model_package.return_value = {
        'InferenceSpecification': {'Containers': [{}]}
    }
    with pytest.raises(SageMakerException, match='missing an S3 artifact URI'):
        client.get_model_s3_key('package')

    boto_client.describe_model_package.return_value = {
        'InferenceSpecification': {'Containers': [{'ModelDataUrl': 's3://bucket'}]}
    }
    with pytest.raises(SageMakerException, match='missing an object key'):
        client.get_model_s3_key('package')

    boto_client.describe_model_package.return_value = {
        'InferenceSpecification': {
            'Containers': [{'ModelDataUrl': 'file:///tmp/model'}]
        }
    }
    with pytest.raises(SageMakerException, match='unsupported model artifact URI'):
        client.get_model_s3_key('package')


def test_create_training_job_submits_expected_payload(
    sagemaker_client: tuple[SageMakerClient, MagicMock],
) -> None:
    client, boto_client = sagemaker_client

    client.create_training_job(
        training_job_name='job-1',
        training_job_config=_training_config(),
        training_hyperparameters={'epochs': 3},
        training_script='sagemaker_finetune.py',
    )

    kwargs = boto_client.create_training_job.call_args.kwargs
    assert kwargs['TrainingJobName'] == 'job-1'
    assert kwargs['HyperParameters']['epochs'] == '3'
    assert kwargs['HyperParameters']['sagemaker_program'] == 'sagemaker_finetune.py'
    assert kwargs['InputDataConfig'][0]['DataSource']['S3DataSource']['S3Uri'] == (
        's3://bucket/datasets/efficientnet/run-12'
    )
    assert kwargs['EnableManagedSpotTraining'] is False


def test_create_training_job_sets_spot_wait_time(
    sagemaker_client: tuple[SageMakerClient, MagicMock],
) -> None:
    client, boto_client = sagemaker_client

    client.create_training_job(
        training_job_name='job-1',
        training_job_config=_training_config(use_spot=True),
        training_hyperparameters={},
        training_script='sagemaker_finetune.py',
    )

    stopping = boto_client.create_training_job.call_args.kwargs['StoppingCondition']
    assert stopping['MaxWaitTimeInSeconds'] == 200


def test_create_training_job_rejects_short_spot_wait(
    sagemaker_client: tuple[SageMakerClient, MagicMock],
) -> None:
    client, boto_client = sagemaker_client

    with pytest.raises(SageMakerException, match='max_wait_time_in_seconds'):
        client.create_training_job(
            training_job_name='job-1',
            training_job_config=_training_config(
                use_spot=True,
                max_wait_time_in_seconds=10,
            ),
            training_hyperparameters={},
            training_script='sagemaker_finetune.py',
        )

    boto_client.create_training_job.assert_not_called()


def test_sagemaker_client_wraps_credential_errors(
    sagemaker_client: tuple[SageMakerClient, MagicMock],
) -> None:
    client, boto_client = sagemaker_client
    boto_client.describe_model_package.side_effect = NoCredentialsError()

    with pytest.raises(SageMakerException, match='invalid credentials'):
        client.get_model_s3_key('package')
