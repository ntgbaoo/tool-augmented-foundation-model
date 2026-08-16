from functools import lru_cache

from server.src.global_config import GlobalConfig
from server.src.service.postgres.postgres_client import PostgresClient
from server.src.service.postgres.prompt_repository import PromptRepositoryPostgres


class ServiceContainer:
    def __init__(self, global_config: GlobalConfig):
        self.global_config = global_config
        self.postgres_client = PostgresClient(global_config.postgres_database_url)
        self.prompt_repository = PromptRepositoryPostgres(self.postgres_client)

    @classmethod
    @lru_cache(maxsize=1)
    def get(cls) -> 'ServiceContainer':
        return cls(GlobalConfig())
