from pathlib import Path
from unittest.mock import MagicMock, patch

from langgraph.prebuilt.tool_node import _get_all_injected_args
from server.src.global_config import GlobalConfig
from server.src.service.llm.tool.definitions.audio_to_text import AudioToTextTool
from server.src.service.llm.tool.definitions.classify_image_by_label import (
    ClIPViTClassifyImageByLabelTool,
)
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


def _clip_model_dir(models_path: Path) -> Path:
    clip_dir = models_path / 'classify_image_by_label' / 'openai--clip-vit-base-patch32'
    clip_dir.mkdir(parents=True, exist_ok=True)
    (clip_dir / 'config.json').write_text('{}')
    return clip_dir


def test_get_tools_returns_configured_tools(tmp_path: Path) -> None:
    models_path = tmp_path / 'pretrain_models'
    model_dir = models_path / 'audio_to_text' / 'openai--whisper-tiny'
    model_dir.mkdir(parents=True)
    (model_dir / 'config.json').write_text('{}')
    _clip_model_dir(models_path)
    sam_weights = models_path / 'image_segmentation' / 'FastSAM-s.pt'
    sam_weights.parent.mkdir(parents=True)
    sam_weights.write_bytes(b'fake-weights')

    with (
        patch(
            'server.src.service.llm.tool.definitions.sam.FastSAM',
            return_value=MagicMock(),
        ),
        patch('server.src.service.llm.tool.definitions.sam.attempt_download_asset'),
        patch(
            'server.src.service.llm.tool.definitions.audio_to_text.AutoProcessor',
        ) as mock_audio_processor_cls,
        patch(
            'server.src.service.llm.tool.definitions.audio_to_text.AutoModelForSpeechSeq2Seq',
        ) as mock_audio_model_cls,
        patch(
            'server.src.service.llm.tool.definitions.audio_to_text.get_device',
        ),
        patch(
            'server.src.service.llm.tool.definitions.classify_image_by_label.CLIPProcessor',
        ) as mock_clip_processor_cls,
        patch(
            'server.src.service.llm.tool.definitions.classify_image_by_label.CLIPModel',
        ) as mock_clip_model_cls,
        patch(
            'server.src.service.llm.tool.definitions.classify_image_by_label.get_device',
        ),
    ):
        mock_audio_processor_cls.from_pretrained.return_value = MagicMock()
        mock_audio_model = MagicMock()
        mock_audio_model.to.return_value = mock_audio_model
        mock_audio_model_cls.from_pretrained.return_value = mock_audio_model
        mock_clip_processor_cls.from_pretrained.return_value = MagicMock()
        mock_clip_model = MagicMock()
        mock_clip_model.to.return_value = mock_clip_model
        mock_clip_model_cls.from_pretrained.return_value = mock_clip_model
        tools = _tool_registry(models_path).get_tools()

    assert len(tools) == 4
    assert isinstance(tools[0], ImageSegmentationTool)
    assert tools[0].name == 'image_segmentation'
    assert tools[0].pretrain_models_path == models_path
    assert isinstance(tools[1], PublishMediaForDisplayTool)
    assert tools[1].name == 'publish_media_for_display'
    assert isinstance(tools[2], AudioToTextTool)
    assert tools[2].name == 'audio_to_text'
    assert tools[2].pretrain_models_path == models_path
    assert isinstance(tools[3], ClIPViTClassifyImageByLabelTool)
    assert tools[3].name == 'classify_image_by_label'
    assert tools[3].pretrain_models_path == models_path


def test_tool_input_schema_exposes_runtime_for_injection(tmp_path: Path) -> None:
    models_path = tmp_path / 'pretrain_models'
    model_dir = models_path / 'audio_to_text' / 'openai--whisper-tiny'
    model_dir.mkdir(parents=True)
    (model_dir / 'config.json').write_text('{}')
    _clip_model_dir(models_path)
    sam_weights = models_path / 'image_segmentation' / 'FastSAM-s.pt'
    sam_weights.parent.mkdir(parents=True)
    sam_weights.write_bytes(b'fake-weights')

    with (
        patch(
            'server.src.service.llm.tool.definitions.sam.FastSAM',
            return_value=MagicMock(),
        ),
        patch('server.src.service.llm.tool.definitions.sam.attempt_download_asset'),
        patch(
            'server.src.service.llm.tool.definitions.audio_to_text.AutoProcessor',
        ) as mock_audio_processor_cls,
        patch(
            'server.src.service.llm.tool.definitions.audio_to_text.AutoModelForSpeechSeq2Seq',
        ) as mock_audio_model_cls,
        patch(
            'server.src.service.llm.tool.definitions.audio_to_text.get_device',
        ),
        patch(
            'server.src.service.llm.tool.definitions.classify_image_by_label.CLIPProcessor',
        ) as mock_clip_processor_cls,
        patch(
            'server.src.service.llm.tool.definitions.classify_image_by_label.CLIPModel',
        ) as mock_clip_model_cls,
        patch(
            'server.src.service.llm.tool.definitions.classify_image_by_label.get_device',
        ),
    ):
        mock_audio_processor_cls.from_pretrained.return_value = MagicMock()
        mock_audio_model = MagicMock()
        mock_audio_model.to.return_value = mock_audio_model
        mock_audio_model_cls.from_pretrained.return_value = mock_audio_model
        mock_clip_processor_cls.from_pretrained.return_value = MagicMock()
        mock_clip_model = MagicMock()
        mock_clip_model.to.return_value = mock_clip_model
        mock_clip_model_cls.from_pretrained.return_value = mock_clip_model
        tool = _tool_registry(models_path).get_tools()[0]

    injected = _get_all_injected_args(tool)
    assert injected.runtime == 'runtime'
    assert 'runtime' in tool.get_input_schema().model_fields
    assert 'runtime' not in tool.tool_call_schema.model_fields
    tool.tool_call_schema.model_json_schema()
