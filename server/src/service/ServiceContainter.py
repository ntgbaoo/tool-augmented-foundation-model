from functools import lru_cache

from server.src.global_config import GlobalConfig
from server.src.service.llm.chain.base import ChainFactory, ChainType
from server.src.service.llm.chain.simple_chain import SimpleChainBuilder
from server.src.service.llm.credentials import LLMCredentials
from server.src.service.llm.llm_service import LLMService
from server.src.service.llm.tool.registry import ToolRegistry
from server.src.service.postgres.attachment_repository import (
    AttachmentRepositoryPostgres,
)
from server.src.service.postgres.postgres_client import PostgresClient
from server.src.service.postgres.prompt_repository import PromptRepositoryPostgres


class ServiceContainer:
    r"""Service container for the application.

    This class is responsible for creating and managing the services for the application.
    """

    def __init__(self, global_config: GlobalConfig):
        self.global_config = global_config

        # Repositories
        self.postgres_client = PostgresClient(global_config.postgres_database_url)
        self.prompt_repository = PromptRepositoryPostgres(self.postgres_client)
        self.attachment_repository = AttachmentRepositoryPostgres(self.postgres_client)

        # Tool Registry
        self.tool_registry = ToolRegistry(
            pretrain_models_path=global_config.pretrain_models_path
        )

        # LLM Services
        llm_credentials = LLMCredentials.from_global_config(global_config)
        self.chain_factory = ChainFactory(
            builders={
                ChainType.SIMPLE_CHAIN: SimpleChainBuilder(),
            }
        )
        self.llm_service = LLMService(llm_credentials, self.chain_factory)

    @classmethod
    @lru_cache(maxsize=1)
    def get(cls) -> 'ServiceContainer':
        return cls(GlobalConfig())
