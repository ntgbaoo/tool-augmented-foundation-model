from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.embeddings import Embeddings
from langgraph.prebuilt.tool_node import _get_all_injected_args

from chatbot.src.global_config import GlobalConfig
from chatbot.src.service.graph.networkX_api_client import NetworkXAPIClient
from chatbot.src.service.llm.tool.definitions.audio_to_text import AudioToTextTool
from chatbot.src.service.llm.tool.definitions.build_graph_from_csv import (
    BuildGraphFromCSVTool,
)
from chatbot.src.service.llm.tool.definitions.classify_image import (
    EfficientNetImageClassificationTool,
)
from chatbot.src.service.llm.tool.definitions.classify_image_by_label import (
    ClIPViTClassifyImageByLabelTool,
)
from chatbot.src.service.llm.tool.definitions.get_networkX_relevant_function import (
    GetNetworkXRelevantFunctionTool,
)
from chatbot.src.service.llm.tool.definitions.link_prediction import (
    KnowledgeGraphLinkPredictionULTRATool,
)
from chatbot.src.service.llm.tool.definitions.networkX_executor import (
    NetworkXExecuteTool,
)
from chatbot.src.service.llm.tool.definitions.preview_csv_media import (
    PreviewCSVMediaTool,
)
from chatbot.src.service.llm.tool.definitions.publish_media import (
    PublishMediaForDisplayTool,
)
from chatbot.src.service.llm.tool.definitions.sam import ImageSegmentationTool
from chatbot.src.service.llm.tool.registry import ToolRegistry
from chatbot.src.service.media_artifacts.s3 import S3Client
from chatbot.src.service.postgres.networkX_function_doc_vector_store import (
    NetworkXFunctionDocVectorStorePostgres,
)


class _StubEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0]


def _tool_registry(models_path: Path) -> ToolRegistry:
    return ToolRegistry(
        pretrain_models_path=models_path,
        s3_client=MagicMock(spec=S3Client),
        global_config=GlobalConfig(),
        networkX_function_doc_vector_store=NetworkXFunctionDocVectorStorePostgres(
            MagicMock()
        ),
        embedding_model=_StubEmbeddings(),
        networkX_api_client=NetworkXAPIClient(),
    )


def _clip_model_dir(models_path: Path) -> Path:
    clip_dir = models_path / 'classify_image_by_label' / 'openai--clip-vit-base-patch32'
    clip_dir.mkdir(parents=True, exist_ok=True)
    (clip_dir / 'config.json').write_text('{}')
    return clip_dir


def _efficientnet_model_dir(models_path: Path) -> Path:
    model_dir = models_path / 'classify_image' / 'google--efficientnet-b0'
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / 'config.json').write_text('{}')
    return model_dir


def _ultra_model_dir(models_path: Path) -> Path:
    model_dir = models_path / 'knowledge_graph_link_prediction' / 'mgalkin--ultra_3g'
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / 'config.json').write_text('{}')
    (model_dir / 'model.safetensors').write_bytes(b'')
    return model_dir


def _enter_registry_tool_mocks(stack: ExitStack) -> tuple[MagicMock, ...]:
    stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.sam.FastSAM',
            return_value=MagicMock(),
        ),
    )
    stack.enter_context(
        patch('chatbot.src.service.llm.tool.definitions.sam.attempt_download_asset'),
    )
    mock_audio_processor_cls = stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.AutoProcessor',
        ),
    )
    mock_audio_model_cls = stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.AutoModelForSpeechSeq2Seq',
        ),
    )
    stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.audio_to_text.get_device',
        ),
    )
    mock_clip_processor_cls = stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.CLIPProcessor',
        ),
    )
    mock_clip_model_cls = stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.CLIPModel',
        ),
    )
    stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image_by_label.get_device',
        ),
    )
    mock_efficientnet_processor_cls = stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.AutoImageProcessor',
        ),
    )
    mock_efficientnet_model_cls = stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.AutoModelForImageClassification',
        ),
    )
    stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.classify_image.get_device',
        ),
    )
    mock_ultra_model = MagicMock()
    mock_ultra_model.to.return_value = mock_ultra_model
    mock_modeling = MagicMock()
    mock_modeling.UltraConfig.from_json_file.return_value = MagicMock()
    mock_modeling.UltraForKnowledgeGraphReasoning.return_value = mock_ultra_model
    stack.enter_context(patch.dict('sys.modules', {'modeling': mock_modeling}))
    stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.link_prediction.load_file',
            return_value={},
        ),
    )
    stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.link_prediction.get_device',
        ),
    )
    stack.enter_context(
        patch(
            'chatbot.src.service.llm.tool.definitions.link_prediction.patch_ultra_layers_for_modern_pyg',
        ),
    )
    return (
        mock_audio_processor_cls,
        mock_audio_model_cls,
        mock_clip_processor_cls,
        mock_clip_model_cls,
        mock_efficientnet_processor_cls,
        mock_efficientnet_model_cls,
    )


def _configure_tool_mocks(
    mock_audio_processor_cls: MagicMock,
    mock_audio_model_cls: MagicMock,
    mock_clip_processor_cls: MagicMock,
    mock_clip_model_cls: MagicMock,
    mock_efficientnet_processor_cls: MagicMock,
    mock_efficientnet_model_cls: MagicMock,
) -> None:
    mock_audio_processor_cls.from_pretrained.return_value = MagicMock()
    mock_audio_model = MagicMock()
    mock_audio_model.to.return_value = mock_audio_model
    mock_audio_model_cls.from_pretrained.return_value = mock_audio_model
    mock_clip_processor_cls.from_pretrained.return_value = MagicMock()
    mock_clip_model = MagicMock()
    mock_clip_model.to.return_value = mock_clip_model
    mock_clip_model_cls.from_pretrained.return_value = mock_clip_model
    mock_efficientnet_processor_cls.from_pretrained.return_value = MagicMock()
    mock_efficientnet_model = MagicMock()
    mock_efficientnet_model.to.return_value = mock_efficientnet_model
    mock_efficientnet_model_cls.from_pretrained.return_value = mock_efficientnet_model


def _seed_registry_model_dirs(models_path: Path) -> None:
    model_dir = models_path / 'audio_to_text' / 'openai--whisper-tiny'
    model_dir.mkdir(parents=True)
    (model_dir / 'config.json').write_text('{}')
    _clip_model_dir(models_path)
    _efficientnet_model_dir(models_path)
    _ultra_model_dir(models_path)
    sam_weights = models_path / 'image_segmentation' / 'FastSAM-s.pt'
    sam_weights.parent.mkdir(parents=True)
    sam_weights.write_bytes(b'fake-weights')


def test_get_tools_returns_configured_tools(tmp_path: Path) -> None:
    models_path = tmp_path / 'pretrain_models'
    _seed_registry_model_dirs(models_path)

    with ExitStack() as stack:
        mocks = _enter_registry_tool_mocks(stack)
        _configure_tool_mocks(*mocks)
        tools = _tool_registry(models_path).get_tools()

    assert len(tools) == 10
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
    assert isinstance(tools[4], EfficientNetImageClassificationTool)
    assert tools[4].name == 'classify_image'
    assert tools[4].pretrain_models_path == models_path
    assert isinstance(tools[5], PreviewCSVMediaTool)
    assert tools[5].name == 'preview_csv_media'
    assert isinstance(tools[6], BuildGraphFromCSVTool)
    assert tools[6].name == 'build_graph_from_csv'
    assert isinstance(tools[7], KnowledgeGraphLinkPredictionULTRATool)
    assert tools[7].name == 'knowledge_graph_link_prediction'
    assert tools[7].pretrain_models_path == models_path
    assert isinstance(tools[8], GetNetworkXRelevantFunctionTool)
    assert tools[8].name == 'get_networkX_relevant_function'
    assert isinstance(tools[9], NetworkXExecuteTool)
    assert tools[9].name == 'networkX_function_executer'


def test_tool_input_schema_exposes_runtime_for_injection(tmp_path: Path) -> None:
    models_path = tmp_path / 'pretrain_models'
    _seed_registry_model_dirs(models_path)

    with ExitStack() as stack:
        mocks = _enter_registry_tool_mocks(stack)
        _configure_tool_mocks(*mocks)
        tool = _tool_registry(models_path).get_tools()[0]

    injected = _get_all_injected_args(tool)
    assert injected.runtime == 'runtime'
    assert 'runtime' in tool.get_input_schema().model_fields
    assert 'runtime' not in tool.tool_call_schema.model_fields
    tool.tool_call_schema.model_json_schema()
