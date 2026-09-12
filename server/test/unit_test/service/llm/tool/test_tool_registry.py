from pathlib import Path
from unittest.mock import MagicMock, patch

from langgraph.prebuilt.tool_node import _get_all_injected_args
from server.src.global_config import GlobalConfig
from server.src.service.llm.tool.definitions.publish_media import (
    PublishMediaForDisplayTool,
)
from server.src.service.llm.tool.definitions.sam import ImageSegmentationTool
from server.src.service.llm.tool.registry import ToolRegistry
from server.src.service.media_artifacts.s3 import S3Client


def _tool_registry(models_path: Path) -> ToolRegistry:
    return ToolRegistry(
        pretrain_models_path=models_path,
        s3_client=MagicMock(spec=S3Client),
        global_config=GlobalConfig(),
    )


def test_get_tools_returns_image_segmentation_tool() -> None:
    models_path = Path('/tmp/pretrain_models')

    with (
        patch(
            'server.src.service.llm.tool.definitions.sam.FastSAM',
            return_value=MagicMock(),
        ),
        patch('server.src.service.llm.tool.definitions.sam.attempt_download_asset'),
    ):
        tools = _tool_registry(models_path).get_tools()

    assert len(tools) == 2
    assert isinstance(tools[0], ImageSegmentationTool)
    assert tools[0].name == 'image_segmentation'
    assert tools[0].pretrain_models_path == models_path
    assert isinstance(tools[1], PublishMediaForDisplayTool)
    assert tools[1].name == 'publish_media_for_display'


def test_tool_input_schema_exposes_runtime_for_injection() -> None:
    models_path = Path('/tmp/pretrain_models')

    with (
        patch(
            'server.src.service.llm.tool.definitions.sam.FastSAM',
            return_value=MagicMock(),
        ),
        patch('server.src.service.llm.tool.definitions.sam.attempt_download_asset'),
    ):
        tool = _tool_registry(models_path).get_tools()[0]

    injected = _get_all_injected_args(tool)
    assert injected.runtime == 'runtime'
    assert 'runtime' in tool.get_input_schema().model_fields
    assert 'runtime' not in tool.tool_call_schema.model_fields
    tool.tool_call_schema.model_json_schema()
