"""Register a completed SageMaker fine-tune job in Model Registry."""

import os
from typing import Any

import boto3
from botocore.exceptions import ClientError

sm = boto3.client('sagemaker')
INFERENCE_IMAGE = os.environ['INFERENCE_IMAGE']


def handler(event: dict[str, Any], context: Any) -> dict[str, str]:
    """Register the training artifact when SageMaker reports Completed."""
    detail = event['detail']
    job_name = detail['TrainingJobName']
    status = detail['TrainingJobStatus']
    job_arn = detail['TrainingJobArn']

    if status != 'Completed':
        return {'job_name': job_name, 'status': status}

    tags = {
        tag['Key']: tag['Value']
        for tag in sm.list_tags(ResourceArn=job_arn).get('Tags', [])
    }
    package_group = tags.get('model_package_group')
    if not package_group:
        return {'job_name': job_name, 'status': 'skipped-missing-tags'}

    _ensure_package_group(package_group)

    if _already_registered(package_group, job_name):
        return {'job_name': job_name, 'status': 'already-registered'}

    job = sm.describe_training_job(TrainingJobName=job_name)
    model_data_url = job['ModelArtifacts']['S3ModelArtifacts']
    response = sm.create_model_package(
        ModelPackageGroupName=package_group,
        ModelPackageDescription=job_name,
        ModelApprovalStatus=tags.get(
            'approval_status',
            'PendingManualApproval',
        ),
        CustomerMetadataProperties={'training_job_name': job_name},
        InferenceSpecification={
            'Containers': [
                {
                    'Image': INFERENCE_IMAGE,
                    'ModelDataUrl': model_data_url,
                }
            ],
            'SupportedContentTypes': ['application/json'],
            'SupportedResponseMIMETypes': ['application/json'],
        },
    )
    return {
        'job_name': job_name,
        'model_package_arn': response['ModelPackageArn'],
    }


def _ensure_package_group(package_group: str) -> None:
    """Create the model package group when it does not already exist."""
    try:
        sm.describe_model_package_group(ModelPackageGroupName=package_group)
        return
    except ClientError as exc:
        if not _is_missing_package_group(exc):
            raise

    try:
        sm.create_model_package_group(
            ModelPackageGroupName=package_group,
            ModelPackageGroupDescription=(f'Model package group {package_group}'),
        )
    except ClientError as exc:
        if not _is_existing_package_group(exc):
            raise


def _is_missing_package_group(exc: ClientError) -> bool:
    error = exc.response.get('Error', {})
    message = str(error.get('Message', ''))
    return error.get('Code') in {'ValidationException', 'ResourceNotFound'} and (
        'Could not find model package group' in message or 'does not exist' in message
    )


def _is_existing_package_group(exc: ClientError) -> bool:
    error = exc.response.get('Error', {})
    message = str(error.get('Message', ''))
    return error.get('Code') in {
        'ValidationException',
        'ResourceInUse',
        'ResourceInUseException',
    } and ('already exists' in message.lower() or 'already exist' in message.lower())


def _already_registered(package_group: str, job_name: str) -> bool:
    """Return whether this training job already has a model package."""
    next_token = None
    while True:
        request: dict[str, Any] = {
            'ModelPackageGroupName': package_group,
            'MaxResults': 100,
        }
        if next_token:
            request['NextToken'] = next_token
        page = sm.list_model_packages(**request)
        for summary in page.get('ModelPackageSummaryList', []):
            detail = sm.describe_model_package(
                ModelPackageName=summary['ModelPackageArn']
            )
            metadata = detail.get('CustomerMetadataProperties') or {}
            if metadata.get('training_job_name') == job_name:
                return True
            if detail.get('ModelPackageDescription') == job_name:
                return True
        next_token = page.get('NextToken')
        if not next_token:
            return False
