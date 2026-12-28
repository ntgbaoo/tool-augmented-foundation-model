from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class SageMakerModelApprovalStatus(str, Enum):
    """Approval status of a SageMaker model package."""

    APPROVED = 'Approved'
    REJECTED = 'Rejected'
    PENDING_MANUAL_APPROVAL = 'PendingManualApproval'


class SageMakerSortCriteria(str, Enum):
    """Sort field used when listing SageMaker model packages."""

    CREATION_TIME = 'CreationTime'
    NAME = 'Name'


class SageMakerModelPackageStatus(str, Enum):
    """Lifecycle status of a SageMaker model package."""

    PENDING = 'Pending'
    IN_PROGRESS = 'InProgress'
    COMPLETED = 'Completed'
    FAILED = 'Failed'
    DELETING = 'Deleting'


class SageMakerModelPackageRegistrationType(str, Enum):
    """How a SageMaker model package was registered."""

    LOGGED = 'Logged'
    REGISTERED = 'Registered'


class SageMakerModelLifeCycle(BaseModel):
    """Lifecycle stage metadata for a SageMaker model package."""

    model_config = ConfigDict(populate_by_name=True)
    stage: Optional[str] = Field(
        default=None,
        alias='Stage',
        description='Current lifecycle stage of the model package',
    )
    stage_status: Optional[str] = Field(
        default=None,
        alias='StageStatus',
        description='Status of the current lifecycle stage',
    )
    stage_description: Optional[str] = Field(
        default=None,
        alias='StageDescription',
        description='Human-readable description of the current lifecycle stage',
    )


class SageMakerModelPackageSummary(BaseModel):
    """Summary of one SageMaker model package returned by list APIs."""

    model_config = ConfigDict(populate_by_name=True)
    model_package_name: Optional[str] = Field(
        default=None,
        alias='ModelPackageName',
        description='Name of the model package',
    )
    model_package_group_name: Optional[str] = Field(
        default=None,
        alias='ModelPackageGroupName',
        description='Name of the model package group',
    )
    model_package_version: Optional[int] = Field(
        default=None,
        alias='ModelPackageVersion',
        description='Version number of the model package',
    )
    model_package_arn: str = Field(
        alias='ModelPackageArn',
        description='ARN of the model package',
    )
    model_package_description: Optional[str] = Field(
        default=None,
        alias='ModelPackageDescription',
        description='Description of the model package',
    )
    creation_time: datetime = Field(
        alias='CreationTime',
        description='When the model package was created',
    )

    last_modified_time: datetime = Field(
        alias='LastModifiedTime',
        description='When the model package was last modified',
    )

    model_package_status: SageMakerModelPackageStatus = Field(
        alias='ModelPackageStatus',
        description='Current status of the model package',
    )
    model_approval_status: Optional[SageMakerModelApprovalStatus] = Field(
        default=None,
        alias='ModelApprovalStatus',
        description='Approval status of the model package',
    )
    model_life_cycle: Optional[SageMakerModelLifeCycle] = Field(
        default=None,
        alias='ModelLifeCycle',
        description='Lifecycle stage metadata for the model package',
    )
    model_package_registration_type: Optional[SageMakerModelPackageRegistrationType] = (
        Field(
            default=None,
            alias='ModelPackageRegistrationType',
            description='How the model package was registered',
        )
    )


class SageMakerListModelPackagesResponse(BaseModel):
    """Parsed response from SageMaker ``ListModelPackages``."""

    model_config = ConfigDict(populate_by_name=True, extra='ignore')
    model_package_summary_list: list[SageMakerModelPackageSummary] = Field(
        default_factory=list,
        alias='ModelPackageSummaryList',
        description='Model package summaries returned by SageMaker',
    )
    next_token: Optional[str] = Field(
        default=None,
        alias='NextToken',
        description='Pagination token for the next page of results',
    )


class SageMakerTrainingJobConfig(BaseModel):
    """SageMaker training-job settings used to start a fine-tune run."""

    training_image: str = Field(description='SageMaker training image URI')
    dataset_s3_key: str = Field(description='S3 dataset directory key')
    model_s3_key: str = Field(description='S3 model directory key')
    instance_type: str = Field(description='SageMaker training instance type')
    instance_count: int = Field(description='Number of training instances', ge=1)
    volume_size_in_gb: int = Field(description='EBS volume size in GB', ge=1)
    max_runtime_in_seconds: int = Field(
        description='Maximum training runtime in seconds',
        ge=1,
    )
    use_spot: bool = Field(description='Whether to use managed spot training')
    max_wait_time_in_seconds: int | None = Field(
        default=None,
        description='Maximum spot wait time in seconds',
        ge=1,
    )
    approval_status: SageMakerModelApprovalStatus = Field(
        default=SageMakerModelApprovalStatus.PENDING_MANUAL_APPROVAL,
        description='Approval status applied when training completes',
    )
