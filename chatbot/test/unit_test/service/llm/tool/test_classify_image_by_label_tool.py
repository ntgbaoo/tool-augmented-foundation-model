import asyncio
import base64
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from langchain_core.tools import ToolException
from langgraph.types import Command
from pydantic import ValidationError

from chatbot.src.dto.request.media import AudioMedia, CsvMedia, ImageMedia
from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from chatbot.src.service.llm.tool.definitions.base import ToolExecutionRuntime
from chatbot.src.service.llm.tool.definitions.classify_image_by_label import (
    DEFAULT_CLIP_VIT_IMAGE_CLASSIFICATION_MODEL_ID,
    ClIPViTClassifyImageByLabelOutput,
    ClIPViTClassifyImageByLabelTool,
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


def _model_dir(pretrain_models_path: Path) -> Path:
    return (
        pretrain_models_path
        / 'classify_image_by_label'
        / DEFAULT_CLIP_VIT_IMAGE_CLASSIFICATION_MODEL_ID.replace('/', '--')
    )


@pytest.fixture
def pretrain_models_path(tmp_path: Path) -> Path:
    models_dir = tmp_path / 'pretrain_models'
    model_dir = _model_dir(models_dir)
    model_dir.mkdir(parents=True)
    (model_dir / 'config.json').write_text('{}')
    return models_dir


@pytest.fixture
def clip_tool(pretrain_models_path: Path) -> ClIPViTClassifyImageByLabelTool:
    return ClIPViTClassifyImageByLabelTool(pretrain_models_path=pretrain_models_path)


@pytest.fixture
def mock_clip() -> tuple[MagicMock, MagicMock]:
    mock_processor = MagicMock()
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    return mock_model, mock_processor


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


def _mock_clip_outputs(logits: list[float]) -> MagicMock:
    mock_outputs = MagicMock()
    mock_outputs.logits_per_image = torch.tensor([logits], dtype=torch.float32)
    return mock_outputs


def test_load_model_weights_downloads_when_missing(tmp_path: Path) -> None:
    pretrain_models_path = tmp_path / 'pretrain_models'
    model_dir = _model_dir(pretrain_models_path)
    mock_processor = MagicMock()
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.snapshot_download',
        ) as mock_download,
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.CLIPProcessor'
        ) as mock_processor_cls,
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.CLIPModel'
        ) as mock_model_cls,
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        mock_processor_cls.from_pretrained.return_value = mock_processor
        mock_model_cls.from_pretrained.return_value = mock_model
        tool = ClIPViTClassifyImageByLabelTool(
            pretrain_models_path=pretrain_models_path
        )
        tool.load_model_weights()

    mock_download.assert_called_once_with(
        repo_id=DEFAULT_CLIP_VIT_IMAGE_CLASSIFICATION_MODEL_ID,
        local_dir=str(model_dir),
    )


def test_execute_returns_classification_command(
    clip_tool: ClIPViTClassifyImageByLabelTool,
    mock_clip: tuple[MagicMock, MagicMock],
) -> None:
    mock_model, mock_processor = mock_clip
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_inputs = MagicMock()
    mock_processor.return_value.to.return_value = mock_inputs
    mock_model.return_value = _mock_clip_outputs([2.0, 0.5, 0.1])

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.ClIPViTClassifyImageByLabelTool.load_model_weights',
            return_value=(mock_model, mock_processor),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = clip_tool.execute(
            runtime,
            reason=TOOL_REASON,
            image_id='image_0',
            candidate_labels=['cat', 'dog'],
        )

    assert isinstance(result, Command)
    message = result.update['messages'][0]
    assert 'cat' in message.content
    assert message.tool_call_id == 'call_1'
    artifact = message.artifact
    assert isinstance(artifact, ClIPViTClassifyImageByLabelOutput)
    assert artifact.predicted_label == 'cat'
    mock_processor.assert_called_once()
    call_kwargs = mock_processor.call_args.kwargs
    assert call_kwargs['text'] == ['cat', 'dog', 'others']


def test_execute_can_predict_others_fallback(
    clip_tool: ClIPViTClassifyImageByLabelTool,
    mock_clip: tuple[MagicMock, MagicMock],
) -> None:
    mock_model, mock_processor = mock_clip
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_processor.return_value.to.return_value = MagicMock()
    mock_model.return_value = _mock_clip_outputs([0.1, 0.2, 3.0])

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.ClIPViTClassifyImageByLabelTool.load_model_weights',
            return_value=(mock_model, mock_processor),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = clip_tool.execute(
            runtime,
            reason=TOOL_REASON,
            image_id='image_0',
            candidate_labels=['invoice', 'receipt'],
        )

    artifact = result.update['messages'][0].artifact
    assert artifact.predicted_label == 'others'


def test_execute_rejects_invalid_input(
    clip_tool: ClIPViTClassifyImageByLabelTool,
) -> None:
    runtime = _runtime()

    with pytest.raises(ValidationError):
        clip_tool.execute(
            runtime, reason=TOOL_REASON, image_id='', candidate_labels=['a', 'b']
        )

    with pytest.raises(ValidationError):
        clip_tool.execute(
            runtime,
            reason=TOOL_REASON,
            image_id='image_0',
            candidate_labels=['only_one'],
        )


def test_execute_raises_when_media_not_found(
    clip_tool: ClIPViTClassifyImageByLabelTool,
) -> None:
    runtime = _runtime(RuntimeMediaRepository())

    with pytest.raises(ToolException, match='Image with id missing not found'):
        clip_tool.execute(
            runtime,
            reason=TOOL_REASON,
            image_id='missing',
            candidate_labels=['cat', 'dog'],
        )


def test_execute_raises_when_media_is_not_image(
    clip_tool: ClIPViTClassifyImageByLabelTool,
) -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        CsvMedia(content_type='text/csv', data=b'name,value\na,1'),
    )
    runtime = _runtime(media_repository)

    with pytest.raises(ToolException, match='is not an image'):
        clip_tool.execute(
            runtime,
            reason=TOOL_REASON,
            image_id='csv_0',
            candidate_labels=['cat', 'dog'],
        )


def test_run_delegates_to_execute(
    clip_tool: ClIPViTClassifyImageByLabelTool,
    mock_clip: tuple[MagicMock, MagicMock],
) -> None:
    mock_model, mock_processor = mock_clip
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_processor.return_value.to.return_value = MagicMock()
    mock_model.return_value = _mock_clip_outputs([1.0, 0.0, 0.0])

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.ClIPViTClassifyImageByLabelTool.load_model_weights',
            return_value=(mock_model, mock_processor),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = clip_tool._run(
            runtime,
            reason=TOOL_REASON,
            image_id='image_0',
            candidate_labels=['cat', 'dog'],
        )

    assert isinstance(result, Command)


def test_aexecute_delegates_to_execute(
    clip_tool: ClIPViTClassifyImageByLabelTool,
    mock_clip: tuple[MagicMock, MagicMock],
) -> None:
    mock_model, mock_processor = mock_clip
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        AudioMedia(content_type='audio/wav', data=b'wav'),
    )
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_processor.return_value.to.return_value = MagicMock()
    mock_model.return_value = _mock_clip_outputs([0.0, 1.0, 0.0])

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.ClIPViTClassifyImageByLabelTool.load_model_weights',
            return_value=(mock_model, mock_processor),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = asyncio.run(
            clip_tool.aexecute(
                runtime,
                reason=TOOL_REASON,
                image_id='image_1',
                candidate_labels=['cat', 'dog'],
            )
        )

    assert isinstance(result, Command)
    assert result.update['messages'][0].artifact.predicted_label == 'dog'
