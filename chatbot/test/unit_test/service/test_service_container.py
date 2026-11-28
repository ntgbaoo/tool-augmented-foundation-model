from pathlib import Path
from unittest.mock import MagicMock, patch

from chatbot.src.service.service_container import ServiceContainer


def test_service_container_wires_tool_registry(tmp_path: Path) -> None:
    mock_config = MagicMock()
    mock_config.postgres_database_url = 'postgresql://user:pass@localhost/db'
    mock_config.postgres_store_url = 'postgresql://user:pass@localhost/db'
    mock_config.pretrain_models_path = tmp_path / 'pretrain_models'
    mock_config.s3_bucket_name = 'test-bucket'
    mock_config.aws_region_name = 'us-east-1'
    mock_config.published_media_s3_prefix = 'local/published_media'

    mock_config.celery_broker_url = 'redis://localhost:6379/0'

    with (
        patch('chatbot.src.service.service_container.PostgresClient'),
        patch(
            'chatbot.src.service.service_container.create_memory_store'
        ) as mock_create_memory_store,
        patch('chatbot.src.service.service_container.PromptRepositoryPostgres'),
        patch('chatbot.src.service.service_container.MediaRepositoryPostgres'),
        patch('chatbot.src.service.service_container.S3Client') as mock_s3_client_cls,
        patch(
            'chatbot.src.service.service_container.ToolRegistry'
        ) as mock_registry_cls,
        patch(
            'chatbot.src.service.service_container.LLMCredentials'
        ) as mock_credentials,
        patch(
            'chatbot.src.service.service_container.redis.Redis.from_url'
        ) as mock_redis,
        patch(
            'chatbot.src.service.service_container.NetworkXFunctionDocVectorStorePostgres'
        ) as mock_vector_store_cls,
        patch(
            'chatbot.src.service.service_container.NetworkXFunctionsEmbeddingAPIClient'
        ),
        patch(
            'chatbot.src.service.service_container.create_embeddings'
        ) as mock_create_embeddings,
        patch(
            'chatbot.src.service.service_container.NetworkXAPIClient'
        ) as mock_nx_client_cls,
    ):
        mock_credentials.from_global_config.return_value = MagicMock()
        mock_s3_instance = MagicMock()
        mock_s3_client_cls.return_value = mock_s3_instance
        mock_registry_instance = MagicMock()
        mock_registry_cls.return_value = mock_registry_instance
        mock_redis_instance = MagicMock()
        mock_redis.return_value = mock_redis_instance
        mock_vector_store = MagicMock()
        mock_vector_store_cls.return_value = mock_vector_store
        mock_embedding_model = MagicMock()
        mock_create_embeddings.return_value = mock_embedding_model
        mock_nx_client = MagicMock()
        mock_nx_client_cls.return_value = mock_nx_client
        mock_memory_store = MagicMock()
        mock_create_memory_store.return_value = mock_memory_store
        container = ServiceContainer(mock_config)

    mock_create_memory_store.assert_called_once_with(
        'postgresql://user:pass@localhost/db',
    )
    assert container.memory_store is mock_memory_store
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
        networkX_function_doc_vector_store=mock_vector_store,
        embedding_model=mock_embedding_model,
        networkX_api_client=mock_nx_client,
    )
    mock_create_embeddings.assert_called_once_with(
        mock_config.embedding_model_spec,
        mock_credentials.from_global_config.return_value,
    )
    assert container.s3_client is mock_s3_instance
    assert container.tool_registry is mock_registry_instance
