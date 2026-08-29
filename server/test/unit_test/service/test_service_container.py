from pathlib import Path
from unittest.mock import MagicMock, patch

from server.src.service.llm.tool.definitions.sam import DEFAULT_FASTSAM_MODEL_ID
from server.src.service.ServiceContainter import ServiceContainer


def test_service_container_wires_tool_registry(tmp_path: Path) -> None:
    mock_config = MagicMock()
    mock_config.postgres_database_url = 'postgresql://user:pass@localhost/db'
    mock_config.pretrain_models_path = tmp_path / 'pretrain_models'

    with (
        patch('server.src.service.ServiceContainter.PostgresClient'),
        patch('server.src.service.ServiceContainter.PromptRepositoryPostgres'),
        patch('server.src.service.ServiceContainter.AttachmentRepositoryPostgres'),
        patch(
            'server.src.service.ServiceContainter.LLMCredentials'
        ) as mock_credentials,
        patch(
            'server.src.service.llm.tool.definitions.sam.FastSAM',
            return_value=MagicMock(),
        ),
        patch('server.src.service.llm.tool.definitions.sam.attempt_download_asset'),
    ):
        mock_credentials.from_global_config.return_value = MagicMock()
        container = ServiceContainer(mock_config)

    assert container.tool_registry.pretrain_models_path == tmp_path / 'pretrain_models'
    tools = container.tool_registry.get_tools()
    assert len(tools) == 1
    assert (
        tools[0].model_path == (tmp_path / 'pretrain_models') / DEFAULT_FASTSAM_MODEL_ID
    )
