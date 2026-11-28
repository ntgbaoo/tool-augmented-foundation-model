import asyncio
import base64
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from langchain_core.tools import ToolException
from langgraph.types import Command
from pydantic import ValidationError

from chatbot.src.dto.request.media import CsvMedia, ImageMedia
from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from chatbot.src.service.llm.tool.definitions.base import ToolExecutionRuntime
from chatbot.src.service.llm.tool.definitions.sam import (
    DEFAULT_FASTSAM_MODEL_ID,
    ImageSegmentationTool,
    ImageSegmentationToolOutput,
    SegmentedImage,
)
from chatbot.src.service.llm.tool.runtime import ToolRuntimeContext
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)
from chatbot.test.unit_test.service.llm.tool.constants import TOOL_REASON

TINY_PNG = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ'
    'AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='
)


@pytest.fixture
def pretrain_models_path(tmp_path: Path) -> Path:
    models_dir = tmp_path / 'pretrain_models'
    models_dir.mkdir()
    (models_dir / DEFAULT_FASTSAM_MODEL_ID).write_bytes(b'fake-weights')
    return models_dir


@pytest.fixture
def sam_tool(pretrain_models_path: Path) -> ImageSegmentationTool:
    return ImageSegmentationTool(pretrain_models_path=pretrain_models_path)


@pytest.fixture
def mock_fastsam_model() -> MagicMock:
    return MagicMock()


def _runtime(
    media_repository: RuntimeMediaRepository | None = None,
    tool_call_id: str = 'call_1',
) -> ToolExecutionRuntime:
    runtime = MagicMock(spec=ToolExecutionRuntime)
    runtime.context = ToolRuntimeContext(
        media_repository=media_repository or RuntimeMediaRepository(),
        graph_repository=RuntimeGraphRepository(),
        prompt_request_id='prompt-req-1',
    )
    runtime.tool_call_id = tool_call_id
    return runtime


def _mock_segmentation_result(
    scores: tuple[float, ...] = (0.9,),
    boxes: tuple[tuple[int, int, int, int], ...] = ((0, 0, 1, 1),),
) -> MagicMock:
    mock_result = MagicMock()
    masks_np = np.zeros((len(scores), 1, 1), dtype=bool)
    masks_np[:, 0, 0] = True

    mock_masks = MagicMock()
    mock_masks.data.cpu.return_value.numpy.return_value = masks_np

    mock_xyxy = MagicMock()
    mock_xyxy.cpu.return_value.numpy.return_value.astype.return_value = np.array(
        boxes,
        dtype=int,
    )

    mock_conf = MagicMock()
    mock_conf.cpu.return_value.numpy.return_value.astype.return_value = np.array(
        scores,
        dtype=float,
    )

    mock_boxes = MagicMock()
    mock_boxes.xyxy = mock_xyxy
    mock_boxes.conf = mock_conf

    mock_result.masks = mock_masks
    mock_result.boxes = mock_boxes
    return mock_result


def test_load_model_weights_downloads_when_missing(tmp_path: Path) -> None:
    pretrain_models_path = tmp_path / 'pretrain_models'
    weights_path = (
        pretrain_models_path / 'image_segmentation' / DEFAULT_FASTSAM_MODEL_ID
    )

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.attempt_download_asset',
        ) as mock_download,
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.FastSAM',
            return_value=MagicMock(),
        ),
    ):
        tool = ImageSegmentationTool(pretrain_models_path=pretrain_models_path)
        tool.load_model_weights()

    mock_download.assert_called_once_with(weights_path.resolve())


def test_execute_returns_segmentation_command(
    sam_tool: ImageSegmentationTool,
    mock_fastsam_model: MagicMock,
) -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_fastsam_model.return_value = [
        _mock_segmentation_result(
            scores=(0.5, 0.9),
            boxes=((0, 0, 1, 1), (0, 0, 1, 1)),
        )
    ]

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.ImageSegmentationTool.load_model_weights',
            return_value=mock_fastsam_model,
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = sam_tool.execute(
            runtime, reason=TOOL_REASON, image_id='image_0', top_k=1
        )

    assert isinstance(result, Command)
    assert result.update is not None
    assert result.update['media_ids'] == ['image_1']
    assert len(result.update['messages']) == 1
    message = result.update['messages'][0]
    assert 'Image segmented successfully' in message.content
    assert message.tool_call_id == 'call_1'
    artifact = message.artifact
    assert isinstance(artifact, ImageSegmentationToolOutput)
    assert artifact.components is not None
    assert len(artifact.components) == 1
    assert isinstance(artifact.components[0], SegmentedImage)
    assert artifact.components[0].scores == pytest.approx(0.9)
    assert media_repository.get('image_1') is not None


def test_execute_rejects_invalid_input(sam_tool: ImageSegmentationTool) -> None:
    runtime = _runtime()

    with pytest.raises(ValidationError):
        sam_tool.execute(runtime, reason=TOOL_REASON, image_id='')


def test_execute_raises_when_media_not_found(sam_tool: ImageSegmentationTool) -> None:
    runtime = _runtime(RuntimeMediaRepository())

    with pytest.raises(ToolException, match='Image with id missing not found'):
        sam_tool.execute(runtime, reason=TOOL_REASON, image_id='missing')


def test_execute_raises_when_media_is_not_image(
    sam_tool: ImageSegmentationTool,
) -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        CsvMedia(content_type='text/csv', data=b'name,value\na,1'),
    )
    runtime = _runtime(media_repository)

    with pytest.raises(ToolException, match='is not an image'):
        sam_tool.execute(runtime, reason=TOOL_REASON, image_id='csv_0')


def test_execute_returns_no_segments_message_when_masks_missing(
    sam_tool: ImageSegmentationTool,
    mock_fastsam_model: MagicMock,
) -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_result = MagicMock()
    mock_result.masks = None
    mock_fastsam_model.return_value = [mock_result]

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.ImageSegmentationTool.load_model_weights',
            return_value=mock_fastsam_model,
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = sam_tool.execute(runtime, reason=TOOL_REASON, image_id='image_0')

    message = result.update['messages'][0]
    assert 'No segments found.' in message.content


def test_execute_limits_segments_to_top_k(
    sam_tool: ImageSegmentationTool,
    mock_fastsam_model: MagicMock,
) -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_fastsam_model.return_value = [
        _mock_segmentation_result(
            scores=(0.7, 0.9, 0.8),
            boxes=((0, 0, 1, 1), (0, 0, 1, 1), (0, 0, 1, 1)),
        )
    ]

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.ImageSegmentationTool.load_model_weights',
            return_value=mock_fastsam_model,
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = sam_tool.execute(
            runtime, reason=TOOL_REASON, image_id='image_0', top_k=2
        )

    assert len(result.update['media_ids']) == 2


def test_execute_returns_no_segments_when_top_segment_index_is_zero(
    sam_tool: ImageSegmentationTool,
    mock_fastsam_model: MagicMock,
) -> None:
    """Documents current behavior: `not keep.any()` treats index 0 as falsy."""
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_fastsam_model.return_value = [_mock_segmentation_result(scores=(0.9,))]

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.ImageSegmentationTool.load_model_weights',
            return_value=mock_fastsam_model,
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = sam_tool.execute(
            runtime, reason=TOOL_REASON, image_id='image_0', top_k=1
        )

    assert 'media_ids' not in result.update
    assert 'No segments found.' in result.update['messages'][0].content


def test_run_delegates_to_execute(
    sam_tool: ImageSegmentationTool,
    mock_fastsam_model: MagicMock,
) -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_fastsam_model.return_value = [
        _mock_segmentation_result(
            scores=(0.5, 0.9),
            boxes=((0, 0, 1, 1), (0, 0, 1, 1)),
        )
    ]

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.ImageSegmentationTool.load_model_weights',
            return_value=mock_fastsam_model,
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = sam_tool._run(runtime, reason=TOOL_REASON, image_id='image_0', top_k=1)

    assert isinstance(result, Command)


def test_aexecute_delegates_to_execute(
    sam_tool: ImageSegmentationTool,
    mock_fastsam_model: MagicMock,
) -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_fastsam_model.return_value = [
        _mock_segmentation_result(
            scores=(0.5, 0.9),
            boxes=((0, 0, 1, 1), (0, 0, 1, 1)),
        )
    ]

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.ImageSegmentationTool.load_model_weights',
            return_value=mock_fastsam_model,
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = asyncio.run(
            sam_tool.aexecute(runtime, reason=TOOL_REASON, image_id='image_0', top_k=1)
        )

    assert isinstance(result, Command)


def test_arun_delegates_to_execute(
    sam_tool: ImageSegmentationTool,
    mock_fastsam_model: MagicMock,
) -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_fastsam_model.return_value = [
        _mock_segmentation_result(
            scores=(0.5, 0.9),
            boxes=((0, 0, 1, 1), (0, 0, 1, 1)),
        )
    ]

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.ImageSegmentationTool.load_model_weights',
            return_value=mock_fastsam_model,
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = asyncio.run(
            sam_tool._arun(runtime, reason=TOOL_REASON, image_id='image_0', top_k=1)
        )

    assert isinstance(result, Command)
