from datetime import datetime, timezone

from model_service.src.service.sagemaker.sagemaker_model import (
    SageMakerListModelPackagesResponse,
    SageMakerModelApprovalStatus,
    SageMakerTrainingJobConfig,
)


def test_list_model_packages_response_accepts_aliases() -> None:
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    response = SageMakerListModelPackagesResponse.model_validate(
        {
            'ModelPackageSummaryList': [
                {
                    'ModelPackageArn': 'arn:package',
                    'CreationTime': now,
                    'LastModifiedTime': now,
                    'ModelPackageStatus': 'Completed',
                    'ModelApprovalStatus': 'Approved',
                    'ModelLifeCycle': {'Stage': 'Production'},
                }
            ],
            'NextToken': 'token',
        }
    )

    package = response.model_package_summary_list[0]
    assert package.model_package_arn == 'arn:package'
    assert package.model_approval_status == SageMakerModelApprovalStatus.APPROVED
    assert package.model_life_cycle is not None
    assert package.model_life_cycle.stage == 'Production'
    assert response.next_token == 'token'


def test_training_job_config_defaults_approval_status() -> None:
    config = SageMakerTrainingJobConfig(
        training_image='image',
        dataset_s3_key='dataset',
        model_s3_key='model',
        instance_type='ml.g4dn.xlarge',
        instance_count=1,
        volume_size_in_gb=30,
        max_runtime_in_seconds=3600,
        use_spot=False,
    )

    assert (
        config.approval_status == SageMakerModelApprovalStatus.PENDING_MANUAL_APPROVAL
    )
