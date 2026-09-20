import io
import logging
from pathlib import Path
from typing import Any, Type

import librosa
from huggingface_hub import snapshot_download
from langchain_core.messages.tool import ToolMessage
from langchain_core.tools import ToolException
from langgraph.types import Command
from pydantic import BaseModel, Field, PrivateAttr
from server.src.dto.request.media import MediaKind
from server.src.service.llm.tool.definitions.base import (
    BaseToolDefinition,
    RuntimeAwareToolInput,
    ToolExecutionRuntime,
)
from server.src.utils.torch_util import get_device
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


class AudioToTextToolInput(RuntimeAwareToolInput):
    r"""Input schema for the audio-to-text tool.

    Args:
        audio_id (str): Runtime media ID of the audio to transcribe.
    """

    audio_id: str = Field(
        description='The id of the audio within global context to transcribe.',
        min_length=1,
    )


class AudioToTextToolOutput(BaseModel):
    r"""Structured tool output containing transcribed speech text.

    Args:
        text (str): Transcription produced from the input audio artifact.
    """

    text: str = Field(
        description='The transcribed speech text from the audio.',
        min_length=1,
    )


DEFAULT_AUDIO_TO_TEXT_MODEL_ID = 'openai/whisper-tiny'


class AudioToTextTool(BaseToolDefinition):
    r"""Transcribe speech from an audio artifact in the runtime media repository.

    Uses Whisper on the audio referenced by ``audio_id``. Downloads model weights
    under ``pretrain_models_path`` on first initialization and returns transcribed
    text as tool output.

    Args:
        pretrain_models_path (Path): Directory containing downloaded Whisper weights.
    """

    name: str = 'audio_to_text'
    description: str = """
        Call this tool when you need to transcribe speech or convert audio to text.
        Takes an audio artifact from the runtime media repository and returns the
        transcribed text. Use for transcription, speech summarization, or any task
        that requires understanding spoken content in an audio file.
    """

    args_schema: Type[BaseModel] = AudioToTextToolInput

    pretrain_models_path: Path = Field(
        description='The path to the pretrain models directory.',
    )

    _model: Any = PrivateAttr(default=None)
    _weights_path: Path = PrivateAttr()
    _processor: Any = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self.pretrain_models_path.mkdir(parents=True, exist_ok=True)
        # HF repo ids contain "/" — use a safe dir name under pretrain_models_path
        model_dir = (
            self.pretrain_models_path
            / self.name
            / DEFAULT_AUDIO_TO_TEXT_MODEL_ID.replace('/', '--')
        )
        self._weights_path = model_dir
        # Download once if not cached locally (check a marker file, not just the dir)
        if not (model_dir / 'config.json').exists():
            snapshot_download(
                repo_id=DEFAULT_AUDIO_TO_TEXT_MODEL_ID,
                local_dir=str(model_dir),
            )
        device = get_device()
        self._processor = AutoProcessor.from_pretrained(str(model_dir))
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(str(model_dir)).to(
            device
        )
        self._model.eval()

    def execute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        logging.info(f'{self.__class__.__name__} executing with input: {kwargs}')
        input = AudioToTextToolInput.model_validate(kwargs)
        media_repository = runtime.context.media_repository

        media = media_repository.get_media_artifact(input.audio_id)
        if media is None:
            logging.warning(
                f'{self.__class__.__name__} Caller provided audio id {input.audio_id} '
                'but it was not found in media repository.'
            )
            raise ToolException(
                f'Audi with id {input.audio_id} not found in media repository.'
                f'Please select an audio from this list: {media_repository.get_media_ids_by_kind(MediaKind.AUDIO)}'
            )

        if media.kind != MediaKind.AUDIO:
            logging.warning(
                f'{self.__class__.__name__} Caller provided audio id {input.audio_id} '
                'but it is not an audio.'
            )
            raise ToolException(
                f'Media with id {input.audio_id} is not an audio.'
                f'Please select an audio from this list: {media_repository.get_media_ids_by_kind(MediaKind.AUDIO)}'
            )

        logging.info(
            f'{self.__class__.__name__} Starting processing audio id {input.audio_id}.'
        )
        audio, _ = librosa.load(io.BytesIO(media.data), sr=16000, mono=True)
        inputs = self._processor(audio, sampling_rate=16000, return_tensors='pt').to(
            get_device()
        )
        predicted_ids = self._model.generate(**inputs)

        text = self._processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

        if text is None or len(text) == 0:
            logging.error(
                f'{self.__class__.__name__} Fail to translate audio id {input.audio_id} '
                'to text. Returned text is None or empty.'
            )
            raise ToolException('Fail to translate audio to text. Please try again.')

        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content=text,
                        tool_call_id=runtime.tool_call_id,
                        artifact=AudioToTextToolOutput(text=text),
                    )
                ],
            }
        )
