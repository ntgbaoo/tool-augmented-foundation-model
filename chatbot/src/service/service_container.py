from functools import lru_cache

import redis

from chatbot.src.global_config import GlobalConfig
from chatbot.src.service.embedding.networkX_function_embedding_client import (
    NetworkXFunctionsEmbeddingAPIClient,
)
from chatbot.src.service.graph.networkX_api_client import NetworkXAPIClient
from chatbot.src.service.llm.chain.base import ChainFactory, ChainType
from chatbot.src.service.llm.chain.simple_chain import SimpleChainBuilder
from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.embedding.factory import create_embeddings
from chatbot.src.service.llm.llm_service import LLMService
from chatbot.src.service.llm.tool.registry import ToolRegistry
from chatbot.src.service.media_artifacts.s3 import S3Client
from chatbot.src.service.postgres.media_repository import (
    MediaRepositoryPostgres,
)
from chatbot.src.service.postgres.memory_store import create_memory_store
from chatbot.src.service.postgres.networkX_function_doc_vector_store import (
    NetworkXFunctionDocVectorStorePostgres,
)
from chatbot.src.service.postgres.postgres_client import PostgresClient
from chatbot.src.service.postgres.prompt_repository import PromptRepositoryPostgres


class ServiceContainer:
    r"""Service container for the application.

    Creates repositories, the LangGraph memory store, LLM services, Redis, and
    the vector store used by the API and Celery workers.
    """

    def __init__(self, global_config: GlobalConfig):
        self.global_config = global_config

        # Repositories
        self.postgres_client = PostgresClient(global_config.postgres_database_url)
        self.prompt_repository = PromptRepositoryPostgres(self.postgres_client)
        self.media_repository = MediaRepositoryPostgres(self.postgres_client)
        self.memory_store = create_memory_store(global_config.postgres_store_url)

        # S3 client
        self.s3_client = S3Client(
            bucket_name=global_config.s3_bucket_name,
            region_name=global_config.aws_region_name,
        )

        # LLM Services
        llm_credentials = LLMCredentials.from_global_config(global_config)
        self.chain_factory = ChainFactory(
            builders={
                ChainType.SIMPLE_CHAIN: SimpleChainBuilder(),
            }
        )
        self.llm_service = LLMService(
            llm_credentials,
            self.chain_factory,
            memory_store=self.memory_store,
        )

        # Redis client
        self.redis_client = redis.Redis.from_url(self.global_config.celery_broker_url)

        # Vector store
        self.networkX_function_doc_vector_store = (
            NetworkXFunctionDocVectorStorePostgres(self.postgres_client)
        )

        # NetworkX
        self.networkX_api_client = NetworkXAPIClient()

        # Embedding model (spec loaded from YAML via GlobalConfig)
        self.embedding_model = create_embeddings(
            global_config.embedding_model_spec,
            llm_credentials,
        )

        # Embedding API client
        self.networkX_functions_embedding_api_client = NetworkXFunctionsEmbeddingAPIClient(
            networkX_function_doc_vector_store=self.networkX_function_doc_vector_store,
            networkX_api_client=self.networkX_api_client,
            embedder=self.embedding_model,
        )

        # Tool Registry
        self.tool_registry = ToolRegistry(
            pretrain_models_path=global_config.pretrain_models_path,
            s3_client=self.s3_client,
            global_config=global_config,
            networkX_function_doc_vector_store=self.networkX_function_doc_vector_store,
            embedding_model=self.embedding_model,
            networkX_api_client=self.networkX_api_client,
        )

    @classmethod
    @lru_cache(maxsize=1)
    def get(cls) -> 'ServiceContainer':
        return cls(GlobalConfig())
