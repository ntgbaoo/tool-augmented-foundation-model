from pathlib import Path
from unittest.mock import patch

import chatbot.src.global_config as global_config_module
from chatbot.src.global_config import DEFAULT_LOG_LEVEL, GlobalConfig
from chatbot.src.service.llm.embedding.model_spec import (
    EmbeddingModelProvider,
    GeminiEmbeddingModel,
)


def _reset_global_config() -> None:
    global_config_module.GlobalConfig._initialized = False
    global_config_module.GlobalConfig.instance = None


def test_global_config_falls_back_for_invalid_log_level(monkeypatch) -> None:
    _reset_global_config()
    monkeypatch.setenv('LOG_LEVEL', 'NOT_A_LEVEL')

    config = GlobalConfig()

    assert config.log_level == DEFAULT_LOG_LEVEL


def test_global_config_orchestrator_agent_runtime_config_default(
    monkeypatch,
) -> None:
    _reset_global_config()
    monkeypatch.delenv('ORCHESTRATOR_AGENT_RUNTIME_CONFIG', raising=False)

    with patch('chatbot.src.global_config.load_dotenv'):
        config = GlobalConfig()

    assert config.orchestrator_agent_runtime_config == 'gemini_simple_chain'


def test_global_config_orchestrator_agent_runtime_config_from_env(
    monkeypatch,
) -> None:
    _reset_global_config()
    monkeypatch.setenv('ORCHESTRATOR_AGENT_RUNTIME_CONFIG', 'custom-profile')

    with patch('chatbot.src.global_config.load_dotenv'):
        config = GlobalConfig()

    assert config.orchestrator_agent_runtime_config == 'custom-profile'


def test_global_config_pretrain_models_path_default(monkeypatch) -> None:
    _reset_global_config()
    monkeypatch.delenv('PRETRAIN_MODELS_PATH', raising=False)

    with patch('chatbot.src.global_config.load_dotenv'):
        config = GlobalConfig()

    assert config.pretrain_models_path == Path('chatbot/pretrain_models')


def test_global_config_pretrain_models_path_from_env(monkeypatch) -> None:
    _reset_global_config()
    monkeypatch.setenv('PRETRAIN_MODELS_PATH', '/data/models')

    with patch('chatbot.src.global_config.load_dotenv'):
        config = GlobalConfig()

    assert config.pretrain_models_path == Path('/data/models')


def test_global_config_s3_defaults(monkeypatch) -> None:
    _reset_global_config()
    monkeypatch.delenv('S3_BUCKET_NAME', raising=False)
    monkeypatch.delenv('AWS_REGION', raising=False)
    monkeypatch.delenv('PUBLISHED_MEDIA_S3_PREFIX', raising=False)

    with patch('chatbot.src.global_config.load_dotenv'):
        config = GlobalConfig()

    assert config.s3_bucket_name == ''
    assert config.aws_region_name == ''
    assert config.published_media_s3_prefix == 'local/published_media'


def test_global_config_embedding_config_path_default(monkeypatch) -> None:
    _reset_global_config()
    monkeypatch.delenv('EMBEDDING_CONFIG_PATH', raising=False)

    with patch('chatbot.src.global_config.load_dotenv'):
        config = GlobalConfig()

    assert config.embedding_config_path == Path('chatbot/config/embedding.yaml')


def test_global_config_embedding_config_path_from_env(monkeypatch) -> None:
    _reset_global_config()
    monkeypatch.setenv('EMBEDDING_CONFIG_PATH', '/tmp/embedding.yaml')

    with patch('chatbot.src.global_config.load_dotenv'):
        config = GlobalConfig()

    assert config.embedding_config_path == Path('/tmp/embedding.yaml')


def test_global_config_embedding_model_spec_loads_yaml(
    monkeypatch, tmp_path: Path
) -> None:
    yaml_path = tmp_path / 'embedding.yaml'
    yaml_path.write_text(
        'provider: gemini\nmodel: gemini-embedding-2\n',
        encoding='utf-8',
    )
    _reset_global_config()
    monkeypatch.setenv('EMBEDDING_CONFIG_PATH', str(yaml_path))

    with patch('chatbot.src.global_config.load_dotenv'):
        config = GlobalConfig()

    spec = config.embedding_model_spec
    assert spec.provider == EmbeddingModelProvider.GEMINI
    assert spec.model == GeminiEmbeddingModel.GEMINI_2


def test_global_config_s3_from_env(monkeypatch) -> None:
    _reset_global_config()
    monkeypatch.setenv('S3_BUCKET_NAME', 'my-bucket')
    monkeypatch.setenv('AWS_REGION', 'eu-west-1')
    monkeypatch.setenv('PUBLISHED_MEDIA_S3_PREFIX', 'prod/published')

    with patch('chatbot.src.global_config.load_dotenv'):
        config = GlobalConfig()

    assert config.s3_bucket_name == 'my-bucket'
    assert config.aws_region_name == 'eu-west-1'
    assert config.published_media_s3_prefix == 'prod/published'


def test_postgres_store_url_strips_sqlalchemy_dialect(monkeypatch) -> None:
    _reset_global_config()
    monkeypatch.setenv('DB_HOST', 'db.example')
    monkeypatch.setenv('DB_PORT', '5433')
    monkeypatch.setenv('DB_USER', 'app')
    monkeypatch.setenv('DB_PASSWORD', 'p@ss')
    monkeypatch.setenv('DB_NAME', 'tafm')

    with patch('chatbot.src.global_config.load_dotenv'):
        config = GlobalConfig()

    assert config.postgres_database_url.startswith('postgresql+psycopg://')
    assert config.postgres_store_url.startswith('postgresql://')
    assert '+psycopg' not in config.postgres_store_url
