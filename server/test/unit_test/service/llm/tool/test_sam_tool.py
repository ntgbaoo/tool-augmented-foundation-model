from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from server.src.service.llm.tool.definitions.sam import (
    DEFAULT_FASTSAM_MODEL_ID,
    ImageSegmentationTool,
    ImageSegmentationToolOutput,
)


@pytest.fixture
def pretrain_models_path(tmp_path: Path) -> Path:
    models_dir = tmp_path / 'pretrain_models'
    models_dir.mkdir()
    (models_dir / DEFAULT_FASTSAM_MODEL_ID).write_bytes(b'fake-weights')
    return models_dir


@pytest.fixture
def sam_tool(pretrain_models_path: Path) -> ImageSegmentationTool:
    weights_path = pretrain_models_path / DEFAULT_FASTSAM_MODEL_ID
    with patch(
        'server.src.service.llm.tool.definitions.sam.FastSAM',
        return_value=MagicMock(),
    ) as mock_fastsam:
        tool = ImageSegmentationTool(pretrain_models_path=pretrain_models_path)
    mock_fastsam.assert_called_once_with(str(weights_path))
    return tool


def test_model_post_init_downloads_weights_when_missing(tmp_path: Path) -> None:
    pretrain_models_path = tmp_path / 'pretrain_models'
    weights_path = pretrain_models_path / DEFAULT_FASTSAM_MODEL_ID

    with (
        patch(
            'server.src.service.llm.tool.definitions.sam.attempt_download_asset',
        ) as mock_download,
        patch(
            'server.src.service.llm.tool.definitions.sam.FastSAM',
            return_value=MagicMock(),
        ),
    ):
        ImageSegmentationTool(pretrain_models_path=pretrain_models_path)

    mock_download.assert_called_once_with(weights_path.resolve())


def test_to_content_summarizes_components(sam_tool: ImageSegmentationTool) -> None:
    output = ImageSegmentationToolOutput(
        components=['component_a.png', 'component_b.png'],
    )

    content = sam_tool.to_content(output)

    assert '2 components' in content
    assert 'component_a.png' in content
    assert 'component_b.png' in content
