import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv

_ENV_FILE = Path(__file__).resolve().parents[1] / '.env'

VALID_LOG_LEVELS = frozenset({'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'})
DEFAULT_LOG_LEVEL = 'DEBUG'
DEFAULT_HTTP_SERVER_PORT = 8001
DEFAULT_DB_PORT = 5433
DEFAULT_CELERY_BROKER_URL = 'redis://localhost:6380/0'


class GlobalConfig:
    """Model-service settings loaded from ``model_service/.env``.

    This file is separate from ``chatbot/.env``. Defaults keep Postgres on
    port 5433 and Redis on port 6380.
    """

    instance = None
    _initialized = False

    def __new__(cls):
        if cls.instance is None:
            cls.instance = super().__new__(cls)
        return cls.instance

    def __init__(self):
        if GlobalConfig._initialized:
            return

        GlobalConfig._initialized = True
        load_dotenv(_ENV_FILE, override=True)
        self.http_server_port = int(
            os.getenv('HTTP_SERVER_PORT', str(DEFAULT_HTTP_SERVER_PORT)),
        )
        self.log_level = os.getenv('LOG_LEVEL', DEFAULT_LOG_LEVEL)

        # Postgres
        self.db_host = os.getenv('DB_HOST', 'localhost')
        self.db_port = int(os.getenv('DB_PORT', str(DEFAULT_DB_PORT)))
        self.db_user = os.getenv('DB_USER', '')
        self.db_password = os.getenv('DB_PASSWORD', '')
        self.db_name = os.getenv('DB_NAME', '')

        # Celery
        self.celery_broker_url = os.getenv(
            'CELERY_BROKER_URL',
            DEFAULT_CELERY_BROKER_URL,
        )
        self.celery_result_backend = os.getenv(
            'CELERY_RESULT_BACKEND',
            DEFAULT_CELERY_BROKER_URL,
        )

        # Pretrain models path
        self.pretrain_models_path = Path(
            os.getenv('PRETRAIN_MODELS_PATH', 'model_service/pretrain_models')
        )

        # AWS
        self.aws_region_name = os.getenv('AWS_REGION', '')

        # S3
        self.published_media_s3_prefix = os.getenv(
            'PUBLISHED_MEDIA_S3_PREFIX', 'local/published_media'
        )
        self.s3_bucket_name = os.getenv('S3_BUCKET_NAME', '')
        self.model_weights_s3_prefix = os.getenv('MODEL_WEIGHTS_S3_PREFIX', 'models')
        self.finetune_dataset_s3_prefix = os.getenv(
            'FINETUNE_DATASET_S3_PREFIX',
            'datasets',
        )
        self.sagemaker_submit_s3_prefix = os.getenv(
            'SAGEMAKER_SUBMIT_S3_PREFIX',
            'local/sagemaker/submit',
        )
        self.sagemaker_output_s3_prefix = os.getenv(
            'SAGEMAKER_OUTPUT_S3_PREFIX',
            'local/sagemaker/output',
        )

        # SageMaker
        self.sagemaker_role_arn = os.getenv('SAGEMAKER_ROLE_ARN', '')

        # Models
        self.finetune_api_token = os.getenv('FINETUNE_API_TOKEN', '')
        finetune_configs_path = Path(
            os.getenv(
                'FINETUNE_CONFIGS_PATH',
                'model_service/src/service/model/finetune_config',
            )
        )
        if not finetune_configs_path.is_absolute():
            finetune_configs_path = (
                Path(__file__).resolve().parents[2] / finetune_configs_path
            )
        self.finetune_configs_path = finetune_configs_path

    @property
    def postgres_database_url(self) -> str:
        """Return the SQLAlchemy URL for the model-service database."""
        password = quote_plus(self.db_password)
        return (
            f'postgresql+psycopg://{self.db_user}:{password}'
            f'@{self.db_host}:{self.db_port}/{self.db_name}'
        )

    def s3_uri(self, key_prefix: str) -> str:
        """Return a full ``s3://`` URI for a bucket key prefix."""
        prefix = key_prefix.strip().strip('/')
        return f's3://{self.s3_bucket_name}/{prefix}'

    @property
    def model_weights_s3_uri(self) -> str:
        """Return the S3 URI for registered model weights."""
        return self.s3_uri(self.model_weights_s3_prefix)

    @property
    def finetune_dataset_s3_uri(self) -> str:
        """Return the S3 URI for fine-tune datasets."""
        return self.s3_uri(self.finetune_dataset_s3_prefix)

    @property
    def sagemaker_submit_s3_uri(self) -> str:
        """Return the S3 URI for uploaded SageMaker training scripts."""
        return self.s3_uri(self.sagemaker_submit_s3_prefix)

    @property
    def sagemaker_output_s3_uri(self) -> str:
        """Return the S3 URI for SageMaker training outputs."""
        return self.s3_uri(self.sagemaker_output_s3_prefix)
