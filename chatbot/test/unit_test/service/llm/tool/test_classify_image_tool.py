import asyncio
import base64
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from langchain_core.tools import ToolException
from langgraph.types import Command
from pydantic import ValidationError

from chatbot.src.dto.request.media import CsvMedia, ImageMedia
from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from chatbot.src.service.llm.tool.definitions.base import ToolExecutionRuntime
from chatbot.src.service.llm.tool.definitions.classify_image import (
    DEFAULT_EFFICIENT_NET_MODEL_ID,
    EfficientNetImageClassificationOutput,
    EfficientNetImageClassificationTool,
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
        / 'classify_image'
        / DEFAULT_EFFICIENT_NET_MODEL_ID.replace('/', '--')
    )


@pytest.fixture
def pretrain_models_path(tmp_path: Path) -> Path:
    models_dir = tmp_path / 'pretrain_models'
    model_dir = _model_dir(models_dir)
    model_dir.mkdir(parents=True)
    (model_dir / 'config.json').write_text('{}')
    return models_dir


@pytest.fixture
def classify_image_tool(
    pretrain_models_path: Path,
) -> EfficientNetImageClassificationTool:
    return EfficientNetImageClassificationTool(
        pretrain_models_path=pretrain_models_path,
    )


@pytest.fixture
def mock_efficientnet() -> tuple[MagicMock, MagicMock]:
    mock_processor = MagicMock()
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_model.config.id2label = {281: 'tabby, tabby cat'}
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


def _mock_logits(num_classes: int, winning_index: int) -> MagicMock:
    logits = torch.zeros(1, num_classes)
    logits[0, winning_index] = 100.0
    mock_output = MagicMock()
    mock_output.logits = logits
    return mock_output


def test_load_model_weights_downloads_when_missing(tmp_path: Path) -> None:
    pretrain_models_path = tmp_path / 'pretrain_models'
    model_dir = _model_dir(pretrain_models_path)
    mock_processor = MagicMock()
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.snapshot_download',
        ) as mock_download,
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.AutoImageProcessor',
        ) as mock_processor_cls,
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.AutoModelForImageClassification',
        ) as mock_model_cls,
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        mock_processor_cls.from_pretrained.return_value = mock_processor
        mock_model_cls.from_pretrained.return_value = mock_model
        tool = EfficientNetImageClassificationTool(
            pretrain_models_path=pretrain_models_path,
        )
        tool.load_model_weights()

    mock_download.assert_called_once_with(
        repo_id=DEFAULT_EFFICIENT_NET_MODEL_ID,
        local_dir=str(model_dir),
    )


def test_execute_returns_classification_command(
    classify_image_tool: EfficientNetImageClassificationTool,
    mock_efficientnet: tuple[MagicMock, MagicMock],
) -> None:
    mock_model, mock_processor = mock_efficientnet
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_inputs = MagicMock()
    mock_processor.return_value.to.return_value = mock_inputs
    mock_model.return_value = _mock_logits(1000, 281)

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.EfficientNetImageClassificationTool.load_model_weights',
            return_value=(mock_model, mock_processor),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = classify_image_tool.execute(
            runtime, reason=TOOL_REASON, image_id='image_0'
        )

    assert isinstance(result, Command)
    message = result.update['messages'][0]
    assert 'tabby, tabby cat' in message.content
    assert message.tool_call_id == 'call_1'
    artifact = message.artifact
    assert isinstance(artifact, EfficientNetImageClassificationOutput)
    assert artifact.predicted_label == 'tabby, tabby cat'
    assert artifact.confidence == pytest.approx(
        torch.softmax(mock_model.return_value.logits, dim=-1)[0, 281].item()
    )
    mock_processor.assert_called_once()


def test_execute_resolves_id2label_with_int_keys(
    classify_image_tool: EfficientNetImageClassificationTool,
    mock_efficientnet: tuple[MagicMock, MagicMock],
) -> None:
    mock_model, mock_processor = mock_efficientnet
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_model.config.id2label = {42: 'golden retriever'}
    mock_processor.return_value.to.return_value = MagicMock()
    mock_model.return_value = _mock_logits(1000, 42)

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.EfficientNetImageClassificationTool.load_model_weights',
            return_value=(mock_model, mock_processor),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = classify_image_tool.execute(
            runtime, reason=TOOL_REASON, image_id='image_0'
        )

    assert result.update['messages'][0].artifact.predicted_label == 'golden retriever'


def test_execute_rejects_invalid_input(
    classify_image_tool: EfficientNetImageClassificationTool,
) -> None:
    runtime = _runtime()

    with pytest.raises(ValidationError):
        classify_image_tool.execute(runtime, reason=TOOL_REASON, image_id='')


def test_execute_raises_when_media_not_found(
    classify_image_tool: EfficientNetImageClassificationTool,
) -> None:
    runtime = _runtime(RuntimeMediaRepository())

    with pytest.raises(ToolException, match='Image with id missing not found'):
        classify_image_tool.execute(runtime, reason=TOOL_REASON, image_id='missing')


def test_execute_raises_when_media_is_not_image(
    classify_image_tool: EfficientNetImageClassificationTool,
) -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        CsvMedia(content_type='text/csv', data=b'name,value\na,1'),
    )
    runtime = _runtime(media_repository)

    with pytest.raises(ToolException, match='is not an image'):
        classify_image_tool.execute(runtime, reason=TOOL_REASON, image_id='csv_0')


def test_run_delegates_to_execute(
    classify_image_tool: EfficientNetImageClassificationTool,
    mock_efficientnet: tuple[MagicMock, MagicMock],
) -> None:
    mock_model, mock_processor = mock_efficientnet
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_processor.return_value.to.return_value = MagicMock()
    mock_model.return_value = _mock_logits(1000, 281)

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.EfficientNetImageClassificationTool.load_model_weights',
            return_value=(mock_model, mock_processor),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = classify_image_tool._run(
            runtime, reason=TOOL_REASON, image_id='image_0'
        )

    assert isinstance(result, Command)


def test_aexecute_delegates_to_execute(
    classify_image_tool: EfficientNetImageClassificationTool,
    mock_efficientnet: tuple[MagicMock, MagicMock],
) -> None:
    mock_model, mock_processor = mock_efficientnet
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=TINY_PNG),
    )
    runtime = _runtime(media_repository)
    mock_processor.return_value.to.return_value = MagicMock()
    mock_model.return_value = _mock_logits(1000, 281)

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.EfficientNetImageClassificationTool.load_model_weights',
            return_value=(mock_model, mock_processor),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = asyncio.run(
            classify_image_tool.aexecute(
                runtime, reason=TOOL_REASON, image_id='image_0'
            ),
        )

    assert isinstance(result, Command)
    assert result.update['messages'][0].artifact.predicted_label == 'tabby, tabby cat'
