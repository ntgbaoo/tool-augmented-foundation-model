from pathlib import Path
from unittest.mock import MagicMock, patch

from server.src.service.llm.tool.definitions.sam import (
    DEFAULT_FASTSAM_MODEL_ID,
    ImageSegmentationTool,
)
from server.src.service.llm.tool.registry import ToolRegistry


def test_get_tools_returns_image_segmentation_tool() -> None:
    models_path = Path('/tmp/pretrain_models')

    with (
        patch(
            'server.src.service.llm.tool.definitions.sam.FastSAM',
            return_value=MagicMock(),
        ),
        patch('server.src.service.llm.tool.definitions.sam.attempt_download_asset'),
    ):
        tools = ToolRegistry(pretrain_models_path=models_path).get_tools()

    assert len(tools) == 1
    assert isinstance(tools[0], ImageSegmentationTool)
    assert tools[0].name == 'image_segmentation'
    assert tools[0].model_path == models_path / DEFAULT_FASTSAM_MODEL_ID
