from typing import Any, Callable, Dict, Optional, TypeVar

import boto3
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    ParamValidationError,
    PartialCredentialsError,
    ReadTimeoutError,
)
from pydantic import ValidationError

from model_service.src.exception.aws_exception import SageMakerException
from model_service.src.exception.base import AppError
from model_service.src.service.sagemaker.sagemaker_model import (
    SageMakerListModelPackagesResponse,
    SageMakerModelApprovalStatus,
    SageMakerModelPackageStatus,
    SageMakerSortCriteria,
    SageMakerTrainingJobConfig,
)

T = TypeVar('T')


class SageMakerClient:
    """SageMaker client for listing model packages and starting training jobs."""

    def __init__(
        self,
        sagemaker_role_arn: str,
        root_s3_sagemaker_submit_directory: str,
        root_s3_dataset: str,
        root_s3_model_registry: str,
        root_s3_output: str,
        region_name: str,
    ) -> None:
        """Create the SageMaker boto3 client and store training S3 roots.

        Args:
            sagemaker_role_arn: IAM role SageMaker assumes for training jobs.
            root_s3_sagemaker_submit_directory: S3 URI prefix for uploaded training scripts.
            root_s3_dataset: S3 URI prefix for fine-tune datasets.
            root_s3_model_registry: S3 URI prefix for registered model weights.
            root_s3_output: S3 URI prefix for training outputs.
            region_name: AWS region for the SageMaker client.
        """
        self._sagemaker_role_arn = sagemaker_role_arn
        self._region_name = region_name
        self._sagemaker_client = self._try_catch(
            'sagemaker client initialization',
            lambda: boto3.client('sagemaker', region_name=region_name),
        )
        self._root_s3_sagemaker_submit_directory = (
            root_s3_sagemaker_submit_directory.rstrip('/')
        )
        self._root_s3_dataset = root_s3_dataset.rstrip('/')
        self._root_s3_model_registry = root_s3_model_registry.rstrip('/')
        self._root_s3_output = root_s3_output.rstrip('/')

    def list_model_packages(
        self,
        model_package_group_name: str,
        model_approval_status: SageMakerModelApprovalStatus,
        model_package_status: SageMakerModelPackageStatus,
        sort_by: SageMakerSortCriteria,
        max_results: int = 1,
        descending: bool = True,
        next_token: Optional[str] = None,
    ) -> SageMakerListModelPackagesResponse:
        """List model packages in a group and filter them by status.

        Args:
            model_package_group_name: SageMaker model package group to query.
            model_approval_status: Approval status passed to ``ListModelPackages``.
            model_package_status: Package status kept after the API response.
            sort_by: Field used to sort the SageMaker results.
            max_results: Maximum number of matching packages to return.
            descending: Whether to sort newest or last-named first.
            next_token: Pagination token from a previous list call.

        Returns:
            SageMakerListModelPackagesResponse: Matching package summaries.

        Raises:
            SageMakerException: If the list call fails or the response cannot be parsed.
        """

        def _execute() -> Dict[str, Any]:
            request: Dict[str, Any] = {
                'ModelPackageGroupName': model_package_group_name,
                'ModelApprovalStatus': model_approval_status.value,
                'ModelPackageType': 'Versioned',
                'SortBy': sort_by.value,
                'SortOrder': 'Descending' if descending else 'Ascending',
                'MaxResults': max(max_results, 100),
            }
            if next_token:
                request['NextToken'] = next_token
            return self._sagemaker_client.list_model_packages(**request)

        try:
            model_packages_response = self._try_catch('list model packages', _execute)
        except SageMakerException as exc:
            if 'Could not find model package group' in exc.internal_error_message:
                return SageMakerListModelPackagesResponse()
            raise

        try:
            response = SageMakerListModelPackagesResponse.model_validate(
                model_packages_response
            )
        except ValidationError as e:
            raise SageMakerException(
                'SageMakerClient: Failed to validate model packages list from SageMaker. '
                f'Potentially SageMaker contract changes. Exception :{e}'
            ) from e

        matching_packages = [
            package
            for package in response.model_package_summary_list
            if package.model_package_status == model_package_status
        ]
        response.model_package_summary_list = matching_packages[:max_results]
        return response

    def get_model_s3_key(self, model_package_name: str) -> str:
        """Return the S3 object key for a model package artifact.

        Args:
            model_package_name: SageMaker model package name or ARN.

        Returns:
            str: Object key of the package artifact.

        Raises:
            SageMakerException: If the package has no usable S3 artifact URI.
        """

        def _execute() -> Dict[str, Any]:
            return self._sagemaker_client.describe_model_package(
                ModelPackageName=model_package_name
            )

        detail = self._try_catch('describe model package', _execute)
        try:
            container = detail['InferenceSpecification']['Containers'][0]
            s3_uri = container.get('ModelDataUrl')
            if not s3_uri:
                s3_uri = container['ModelDataSource']['S3DataSource']['S3Uri']
            return self._s3_key_from_uri(s3_uri)
        except (KeyError, IndexError, TypeError) as e:
            raise SageMakerException(
                'SageMakerClient: model package is missing an S3 artifact URI. '
                f'Exception: {e}'
            ) from e

    def _s3_key_from_uri(self, s3_uri: str) -> str:
        """Return the object key from an ``s3://`` or HTTPS S3 URI."""
        if s3_uri.startswith('s3://'):
            _, _, key = s3_uri[len('s3://') :].partition('/')
            if not key:
                raise SageMakerException(
                    f'SageMakerClient: S3 URI is missing an object key: {s3_uri}'
                )
            return key
        if 'amazonaws.com/' in s3_uri:
            return s3_uri.split('amazonaws.com/', 1)[1]
        raise SageMakerException(
            f'SageMakerClient: unsupported model artifact URI: {s3_uri}'
        )

    def create_training_job(
        self,
        training_job_name: str,
        training_job_config: SageMakerTrainingJobConfig,
        training_hyperparameters: dict[str, Any],
        training_script: str,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Start a SageMaker training job for a fine-tune request.

        Args:
            training_job_name: Unique SageMaker training job name.
            training_job_config: Instance, dataset, and stopping settings.
            training_hyperparameters: Hyperparameters forwarded to the training script.
            training_script: File name of the script inside the submit archive.
            tags: Optional SageMaker tags written on the training job.

        Raises:
            SageMakerException: If spot wait time is invalid or the create call fails.
        """

        def _execute() -> None:
            hyperparameters = {
                str(key): str(value) for key, value in training_hyperparameters.items()
            }
            hyperparameters['sagemaker_program'] = training_script
            hyperparameters['sagemaker_submit_directory'] = (
                f'{self._root_s3_sagemaker_submit_directory}/'
                f'{training_job_name}/sourcedir.tar.gz'
            )
            hyperparameters['sagemaker_region'] = self._region_name

            stopping_condition: dict[str, int] = {
                'MaxRuntimeInSeconds': training_job_config.max_runtime_in_seconds,
            }
            if training_job_config.use_spot:
                max_wait_time = training_job_config.max_wait_time_in_seconds
                if max_wait_time is None:
                    max_wait_time = training_job_config.max_runtime_in_seconds * 2
                if max_wait_time < training_job_config.max_runtime_in_seconds:
                    raise SageMakerException(
                        'SageMaker: max_wait_time_in_seconds must be greater than '
                        'or equal to max_runtime_in_seconds.',
                    )
                stopping_condition['MaxWaitTimeInSeconds'] = max_wait_time

            create_kwargs: dict[str, Any] = {
                'TrainingJobName': training_job_name,
                'RoleArn': self._sagemaker_role_arn,
                'AlgorithmSpecification': {
                    'TrainingImage': training_job_config.training_image,
                    'TrainingInputMode': 'File',
                },
                'HyperParameters': hyperparameters,
                'InputDataConfig': [
                    {
                        'ChannelName': 'training',
                        'DataSource': {
                            'S3DataSource': {
                                'S3DataType': 'S3Prefix',
                                'S3Uri': (
                                    f'{self._root_s3_dataset}/'
                                    f'{training_job_config.dataset_s3_key}'
                                ),
                                'S3DataDistributionType': 'FullyReplicated',
                            }
                        },
                    },
                    {
                        'ChannelName': 'model',
                        'DataSource': {
                            'S3DataSource': {
                                'S3DataType': 'S3Prefix',
                                'S3Uri': (
                                    f'{self._root_s3_model_registry}/'
                                    f'{training_job_config.model_s3_key}'
                                ),
                                'S3DataDistributionType': 'FullyReplicated',
                            }
                        },
                    },
                ],
                'OutputDataConfig': {'S3OutputPath': self._root_s3_output},
                'ResourceConfig': {
                    'InstanceType': training_job_config.instance_type,
                    'InstanceCount': training_job_config.instance_count,
                    'VolumeSizeInGB': training_job_config.volume_size_in_gb,
                },
                'StoppingCondition': stopping_condition,
                'EnableManagedSpotTraining': training_job_config.use_spot,
            }
            if tags:
                create_kwargs['Tags'] = [
                    {'Key': key, 'Value': value} for key, value in tags.items()
                ]
            self._sagemaker_client.create_training_job(**create_kwargs)

        self._try_catch('create training job', _execute)

    def _try_catch(self, operation: str, action: Callable[[], T]) -> T:
        r"""Try to execute the action and catch any exceptions.

        Args:
            operation: The operation being performed.
            action: The action to perform.

        Returns:
            The result of the action.
        """
        try:
            return action()
        except AppError:
            raise

        except (NoCredentialsError, PartialCredentialsError) as exc:
            raise SageMakerException(
                f'SageMaker: invalid credentials for {operation}. error: {exc}',
            ) from exc

        except ParamValidationError as exc:
            raise SageMakerException(
                f'SageMaker: invalid parameters for {operation}. error: {exc}',
            ) from exc

        except (
            EndpointConnectionError,
            ConnectTimeoutError,
            ReadTimeoutError,
            ConnectionClosedError,
        ) as exc:
            raise SageMakerException(
                f'SageMaker: {operation} failed due to connection issues. error: {exc}',
            ) from exc

        except (ClientError, BotoCoreError) as exc:
            raise SageMakerException(
                f'SageMaker: {operation} failed due to AWS API error. error: {exc}',
            ) from exc

        except Exception as exc:
            raise SageMakerException(
                f'SageMaker: {operation} failed with unexpected error: {exc}',
            ) from exc
