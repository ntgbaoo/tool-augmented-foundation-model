from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from server.src.service.llm.tool.definitions.sam import (
    ImageSegmentationTool,
    ImageSegmentationToolOutput,
)


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    weights = tmp_path / 'FastSAM-s.pt'
    weights.write_bytes(b'fake-weights')
    return weights


@pytest.fixture
def sam_tool(model_path: Path) -> ImageSegmentationTool:
    with patch(
        'server.src.service.llm.tool.definitions.sam.FastSAM',
        return_value=MagicMock(),
    ) as mock_fastsam:
        tool = ImageSegmentationTool(model_path=model_path)
    mock_fastsam.assert_called_once_with(str(model_path))
    return tool


def test_model_post_init_downloads_weights_when_missing(tmp_path: Path) -> None:
    model_path = tmp_path / 'FastSAM-s.pt'

    with (
        patch(
            'server.src.service.llm.tool.definitions.sam.attempt_download_asset',
        ) as mock_download,
        patch(
            'server.src.service.llm.tool.definitions.sam.FastSAM',
            return_value=MagicMock(),
        ),
    ):
        ImageSegmentationTool(model_path=model_path)

    mock_download.assert_called_once_with(model_path.resolve())


def test_to_content_summarizes_components(sam_tool: ImageSegmentationTool) -> None:
    output = ImageSegmentationToolOutput(
        components=['component_a.png', 'component_b.png'],
    )

    content = sam_tool.to_content(output)

    assert '2 components' in content
    assert 'component_a.png' in content
    assert 'component_b.png' in content
