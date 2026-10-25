from pathlib import Path
from unittest.mock import MagicMock, patch

from server.src.service.service_container import ServiceContainer


def test_service_container_wires_tool_registry(tmp_path: Path) -> None:
    mock_config = MagicMock()
    mock_config.postgres_database_url = 'postgresql://user:pass@localhost/db'
    mock_config.pretrain_models_path = tmp_path / 'pretrain_models'
    mock_config.s3_bucket_name = 'test-bucket'
    mock_config.aws_region_name = 'us-east-1'
    mock_config.published_media_s3_prefix = 'local/published_media'

    mock_config.celery_broker_url = 'redis://localhost:6379/0'

    with (
        patch('server.src.service.service_container.PostgresClient'),
        patch('server.src.service.service_container.PromptRepositoryPostgres'),
        patch('server.src.service.service_container.MediaRepositoryPostgres'),
        patch('server.src.service.service_container.S3Client') as mock_s3_client_cls,
        patch('server.src.service.service_container.ToolRegistry') as mock_registry_cls,
        patch(
            'server.src.service.service_container.LLMCredentials'
        ) as mock_credentials,
        patch(
            'server.src.service.service_container.redis.Redis.from_url'
        ) as mock_redis,
    ):
        mock_credentials.from_global_config.return_value = MagicMock()
        mock_s3_instance = MagicMock()
        mock_s3_client_cls.return_value = mock_s3_instance
        mock_registry_instance = MagicMock()
        mock_registry_cls.return_value = mock_registry_instance
        mock_redis_instance = MagicMock()
        mock_redis.return_value = mock_redis_instance
        container = ServiceContainer(mock_config)

    mock_redis.assert_called_once_with('redis://localhost:6379/0')
    assert container.redis_client is mock_redis_instance
    mock_s3_client_cls.assert_called_once_with(
        bucket_name='test-bucket',
        region_name='us-east-1',
    )
    mock_registry_cls.assert_called_once_with(
        pretrain_models_path=tmp_path / 'pretrain_models',
        s3_client=mock_s3_instance,
        global_config=mock_config,
    )
    assert container.s3_client is mock_s3_instance
    assert container.tool_registry is mock_registry_instance
