import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from langchain_core.tools import ToolException
from langgraph.types import Command
from pydantic import ValidationError

from chatbot.src.dto.request.media import AudioMedia, ImageMedia
from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from chatbot.src.service.llm.tool.definitions.audio_to_text import (
    DEFAULT_AUDIO_TO_TEXT_MODEL_ID,
    AudioToTextTool,
    AudioToTextToolOutput,
)
from chatbot.src.service.llm.tool.definitions.base import ToolExecutionRuntime
from chatbot.src.service.llm.tool.runtime import ToolRuntimeContext
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)
from chatbot.test.unit_test.service.llm.tool.constants import TOOL_REASON


def _model_dir(pretrain_models_path: Path) -> Path:
    return (
        pretrain_models_path
        / 'audio_to_text'
        / DEFAULT_AUDIO_TO_TEXT_MODEL_ID.replace('/', '--')
    )


@pytest.fixture
def pretrain_models_path(tmp_path: Path) -> Path:
    models_dir = tmp_path / 'pretrain_models'
    model_dir = _model_dir(models_dir)
    model_dir.mkdir(parents=True)
    (model_dir / 'config.json').write_text('{}')
    return models_dir


@pytest.fixture
def audio_tool(pretrain_models_path: Path) -> AudioToTextTool:
    return AudioToTextTool(pretrain_models_path=pretrain_models_path)


@pytest.fixture
def mock_whisper() -> tuple[MagicMock, MagicMock]:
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


def test_load_model_weights_downloads_when_missing(tmp_path: Path) -> None:
    pretrain_models_path = tmp_path / 'pretrain_models'
    model_dir = _model_dir(pretrain_models_path)
    mock_processor = MagicMock()
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.snapshot_download',
        ) as mock_download,
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.AutoProcessor'
        ) as mock_processor_cls,
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.AutoModelForSpeechSeq2Seq'
        ) as mock_model_cls,
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        mock_processor_cls.from_pretrained.return_value = mock_processor
        mock_model_cls.from_pretrained.return_value = mock_model
        tool = AudioToTextTool(pretrain_models_path=pretrain_models_path)
        tool.load_model_weights()

    mock_download.assert_called_once_with(
        repo_id=DEFAULT_AUDIO_TO_TEXT_MODEL_ID,
        local_dir=str(model_dir),
    )


def test_execute_returns_transcription_command(
    audio_tool: AudioToTextTool,
    mock_whisper: tuple[MagicMock, MagicMock],
) -> None:
    mock_model, mock_processor = mock_whisper
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        AudioMedia(content_type='audio/wav', data=b'wav-bytes'),
    )
    runtime = _runtime(media_repository)
    waveform = np.array([0.0, 0.1, 0.2], dtype=np.float32)
    mock_inputs = MagicMock()
    mock_processor.return_value.to.return_value = mock_inputs
    mock_model.generate.return_value = torch.tensor([[1, 2, 3]])
    mock_processor.batch_decode.return_value = ['hello world']

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.AudioToTextTool.load_model_weights',
            return_value=(mock_model, mock_processor),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.dto.request.media.AudioMedia.materialize',
            return_value=waveform,
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = audio_tool.execute(runtime, reason=TOOL_REASON, audio_id='audio_0')

    assert isinstance(result, Command)
    assert result.update is not None
    message = result.update['messages'][0]
    assert message.content == 'hello world'
    assert message.tool_call_id == 'call_1'
    assert isinstance(message.artifact, AudioToTextToolOutput)
    assert message.artifact.text == 'hello world'
    mock_model.generate.assert_called_once_with(**mock_inputs)


def test_execute_rejects_invalid_input(audio_tool: AudioToTextTool) -> None:
    runtime = _runtime()

    with pytest.raises(ValidationError):
        audio_tool.execute(runtime, reason=TOOL_REASON, audio_id='')


def test_execute_raises_when_media_not_found(
    audio_tool: AudioToTextTool,
) -> None:
    runtime = _runtime(RuntimeMediaRepository())

    with pytest.raises(ToolException, match='Audi with id missing not found'):
        audio_tool.execute(runtime, reason=TOOL_REASON, audio_id='missing')


def test_execute_raises_when_media_is_not_audio(
    audio_tool: AudioToTextTool,
) -> None:
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        ImageMedia(content_type='image/png', data=b'png-bytes'),
    )
    runtime = _runtime(media_repository)

    with pytest.raises(ToolException, match='is not an audio'):
        audio_tool.execute(runtime, reason=TOOL_REASON, audio_id='image_0')


def test_execute_raises_when_transcription_is_empty(
    audio_tool: AudioToTextTool,
    mock_whisper: tuple[MagicMock, MagicMock],
) -> None:
    mock_model, mock_processor = mock_whisper
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        AudioMedia(content_type='audio/wav', data=b'wav-bytes'),
    )
    runtime = _runtime(media_repository)
    mock_processor.return_value.to.return_value = MagicMock()
    mock_model.generate.return_value = torch.tensor([[1]])
    mock_processor.batch_decode.return_value = ['']

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.AudioToTextTool.load_model_weights',
            return_value=(mock_model, mock_processor),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.dto.request.media.AudioMedia.materialize',
            return_value=np.array([0.0]),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.get_device',
            return_value=torch.device('cpu'),
        ),
        pytest.raises(ToolException, match='Fail to translate audio to text'),
    ):
        audio_tool.execute(runtime, reason=TOOL_REASON, audio_id='audio_0')


def test_run_delegates_to_execute(
    audio_tool: AudioToTextTool,
    mock_whisper: tuple[MagicMock, MagicMock],
) -> None:
    mock_model, mock_processor = mock_whisper
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        AudioMedia(content_type='audio/wav', data=b'wav-bytes'),
    )
    runtime = _runtime(media_repository)
    mock_processor.return_value.to.return_value = MagicMock()
    mock_model.generate.return_value = torch.tensor([[1]])
    mock_processor.batch_decode.return_value = ['hello']

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.AudioToTextTool.load_model_weights',
            return_value=(mock_model, mock_processor),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.dto.request.media.AudioMedia.materialize',
            return_value=np.array([0.0]),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = audio_tool._run(runtime, reason=TOOL_REASON, audio_id='audio_0')

    assert isinstance(result, Command)


def test_aexecute_delegates_to_execute(
    audio_tool: AudioToTextTool,
    mock_whisper: tuple[MagicMock, MagicMock],
) -> None:
    mock_model, mock_processor = mock_whisper
    media_repository = RuntimeMediaRepository()
    media_repository.add(
        AudioMedia(content_type='audio/wav', data=b'wav-bytes'),
    )
    runtime = _runtime(media_repository)
    mock_processor.return_value.to.return_value = MagicMock()
    mock_model.generate.return_value = torch.tensor([[1]])
    mock_processor.batch_decode.return_value = ['hello']

    with (
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.AudioToTextTool.load_model_weights',
            return_value=(mock_model, mock_processor),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.base.release_torch_memory',
        ),
        patch(
            'chatbot.src.dto.request.media.AudioMedia.materialize',
            return_value=np.array([0.0]),
        ),
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.get_device',
            return_value=torch.device('cpu'),
        ),
    ):
        result = asyncio.run(
            audio_tool.aexecute(runtime, reason=TOOL_REASON, audio_id='audio_0')
        )

    assert isinstance(result, Command)
