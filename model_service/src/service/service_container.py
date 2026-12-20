from functools import lru_cache

from model_service.src.global_config import GlobalConfig
from model_service.src.service.model.inference_service import InferenceService
from model_service.src.service.postgres.inference_repository import (
    InferenceRepositoryPostgres,
)
from model_service.src.service.postgres.postgres_client import PostgresClient
from model_service.src.service.s3.s3_client import S3Client


class ServiceContainer:
    r"""Service container for the application."""

    def __init__(self, global_config: GlobalConfig):
        """Build the Postgres, S3, and inference dependencies."""
        self.global_config = global_config

        # Repositories
        self.postgres_client = PostgresClient(global_config.postgres_database_url)
        self.inference_repository = InferenceRepositoryPostgres(self.postgres_client)

        # S3
        self.s3_client = S3Client(
            bucket_name=self.global_config.s3_bucket_name,
            region_name=self.global_config.aws_region_name,
        )

        # Inference service
        self.inference_service = InferenceService(
            s3_client=self.s3_client,
            pretrain_models_path=self.global_config.pretrain_models_path,
        )

    @classmethod
    @lru_cache(maxsize=1)
    def get(cls) -> 'ServiceContainer':
        """Return the process-wide service container."""
        return cls(GlobalConfig())
