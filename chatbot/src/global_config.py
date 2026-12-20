import logging
import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv

from chatbot.src.service.llm.embedding.model_spec import EmbeddingModelSpec

_ENV_FILE = Path(__file__).resolve().parents[1] / '.env'

VALID_LOG_LEVELS = frozenset({'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'})
DEFAULT_LOG_LEVEL = 'DEBUG'
DEFAULT_CORS_ALLOWED_ORIGINS = 'http://localhost:5173'


def _cors_allowed_origins() -> list[str]:
    raw = os.getenv('CORS_ALLOWED_ORIGINS', DEFAULT_CORS_ALLOWED_ORIGINS)
    origins = [origin.strip() for origin in raw.split(',') if origin.strip()]
    return origins or [DEFAULT_CORS_ALLOWED_ORIGINS]


class GlobalConfig:
    r"""Global configuration for the application.

    This class is a singleton that loads the environment variables from ``chatbot/.env``
    and provides a way to access the configuration values.

    The configuration values are loaded from the .env file and are available as properties
    of the class.

    The configuration values are loaded from the .env file and are available as properties
    """

    instance = None
    _initialized = False

    def __new__(cls):
        if cls.instance is None:
            cls.instance = super(GlobalConfig, cls).__new__(cls)

        return cls.instance

    def __init__(self):
        if GlobalConfig._initialized:
            return

        GlobalConfig._initialized = True
        load_dotenv(_ENV_FILE, override=True)
        # App
        self.worker_per_core = int(os.getenv('WORKER_PER_CORE', '1'))
        self.http_server_port = int(os.getenv('HTTP_SERVER_PORT', '8000'))
        self.cors_allowed_origins = _cors_allowed_origins()

        # Celery
        self.celery_broker_url = os.getenv(
            'CELERY_BROKER_URL',
            'redis://localhost:6379/0',
        )
        self.celery_result_backend = os.getenv(
            'CELERY_RESULT_BACKEND',
            'redis://localhost:6379/0',
        )

        # Prompt constraints
        self.prompt_max_length = int(os.getenv('PROMPT_MAX_LENGTH', '1000'))

        # LLM
        self.google_api_key = os.getenv('GOOGLE_API_KEY', '')

        # Postgres
        self.db_host = os.getenv('DB_HOST', 'localhost')
        self.db_port = int(os.getenv('DB_PORT', '5432'))
        self.db_user = os.getenv('DB_USER', '')
        self.db_password = os.getenv('DB_PASSWORD', '')
        self.db_name = os.getenv('DB_NAME', '')

        # Agent runtime configurations
        self.orchestrator_agent_runtime_config = os.getenv(
            'ORCHESTRATOR_AGENT_RUNTIME_CONFIG', 'gemini_simple_chain'
        )

        # Embedding model spec (YAML with provider and model)
        self.embedding_config_path = Path(
            os.getenv('EMBEDDING_CONFIG_PATH', 'chatbot/config/embedding.yaml')
        )

        # Pretrain models path
        self.pretrain_models_path = Path(
            os.getenv('PRETRAIN_MODELS_PATH', 'chatbot/pretrain_models')
        )

        # AWS
        self.aws_region_name = os.getenv('AWS_REGION', '')

        # S3
        self.published_media_s3_prefix = os.getenv(
            'PUBLISHED_MEDIA_S3_PREFIX', 'local/published_media'
        )
        self.s3_bucket_name = os.getenv('S3_BUCKET_NAME', '')

        # Logging (default DEBUG shows all levels; set LOG_LEVEL=INFO to reduce noise)
        log_level = os.getenv('LOG_LEVEL', DEFAULT_LOG_LEVEL).upper()
        if log_level not in VALID_LOG_LEVELS:
            logging.warning(
                'Invalid LOG_LEVEL %r; falling back to %s',
                log_level,
                DEFAULT_LOG_LEVEL,
            )
            log_level = DEFAULT_LOG_LEVEL
        self.log_level = log_level

    @property
    def postgres_database_url(self) -> str:
        password = quote_plus(self.db_password)
        return (
            f'postgresql+psycopg://{self.db_user}:{password}'
            f'@{self.db_host}:{self.db_port}/{self.db_name}'
        )

    @property
    def postgres_store_url(self) -> str:
        """Return a psycopg URL for LangGraph ``PostgresStore``.

        Strips the SQLAlchemy ``+psycopg`` dialect from ``postgres_database_url``.

        Returns:
            str: ``postgresql://...`` connection string.
        """
        return self.postgres_database_url.replace(
            'postgresql+psycopg://',
            'postgresql://',
            1,
        )

    @property
    def embedding_model_spec(self) -> EmbeddingModelSpec:
        r"""Load the embedding provider and model from ``embedding_config_path``.

        Returns:
            EmbeddingModelSpec: Validated spec from the YAML file.

        Raises:
            FileNotFoundError: If ``embedding_config_path`` does not exist.
            ValueError: If the YAML is not a mapping or the provider/model is
                unsupported.
        """
        return EmbeddingModelSpec.from_yaml(self.embedding_config_path)

    @property
    def llm_api_key_vault(self) -> dict[str, str]:
        return {
            'gemini': self.google_api_key,
        }
