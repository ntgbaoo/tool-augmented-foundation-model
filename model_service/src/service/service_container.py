from functools import lru_cache

from model_service.src.global_config import GlobalConfig
from model_service.src.service.model.model_service import ModelService
from model_service.src.service.model.s3_model_weight_resolver import (
    S3ModelWeightResolver,
)
from model_service.src.service.postgres.inference_repository import (
    InferenceRepositoryPostgres,
)
from model_service.src.service.postgres.postgres_client import PostgresClient
from model_service.src.service.s3.s3_client import S3Client
from model_service.src.service.sagemaker.sagemaker_client import SageMakerClient


class ServiceContainer:
    r"""Service container for the application."""

    def __init__(self, global_config: GlobalConfig):
        """Build the Postgres, S3, SageMaker, and inference dependencies."""
        self.global_config = global_config

        # Repositories
        self.postgres_client = PostgresClient(global_config.postgres_database_url)
        self.inference_repository = InferenceRepositoryPostgres(self.postgres_client)

        # S3
        self.s3_client = S3Client(
            bucket_name=self.global_config.s3_bucket_name,
            region_name=self.global_config.aws_region_name,
        )

        # SageMaker
        self.sagemaker_client = SageMakerClient(
            sagemaker_role_arn=self.global_config.sagemaker_role_arn,
            root_s3_sagemaker_submit_directory=(
                self.global_config.sagemaker_submit_s3_uri
            ),
            root_s3_dataset=self.global_config.finetune_dataset_s3_uri,
            root_s3_model_registry=self.global_config.model_weights_s3_uri,
            root_s3_output=self.global_config.sagemaker_output_s3_uri,
            region_name=self.global_config.aws_region_name,
        )

        # Model weights
        self.s3_model_weight_resolver = S3ModelWeightResolver(
            sagemaker_client=self.sagemaker_client,
            s3_client=self.s3_client,
            root_s3_model_registry=self.global_config.model_weights_s3_prefix,
            root_local_model_registry=str(self.global_config.pretrain_models_path),
        )

        # Inference service
        self.inference_service = ModelService(
            s3_client=self.s3_client,
            sagemaker_client=self.sagemaker_client,
            root_s3_sagemaker_submit_directory=(
                self.global_config.sagemaker_submit_s3_uri
            ),
            s3_model_weight_resolver=self.s3_model_weight_resolver,
            finetune_configs_path=self.global_config.finetune_configs_path,
        )

    @classmethod
    @lru_cache(maxsize=1)
    def get(cls) -> 'ServiceContainer':
        """Return the process-wide service container."""
        return cls(GlobalConfig())
