from pathlib import Path
from typing import List

from pydantic import BaseModel, ConfigDict
from server.src.global_config import GlobalConfig
from server.src.service.llm.tool.definitions.audio_to_text import AudioToTextTool
from server.src.service.llm.tool.definitions.base import BaseToolDefinition
from server.src.service.llm.tool.definitions.build_graph_from_csv import (
    BuildGraphFromCSVTool,
)
from server.src.service.llm.tool.definitions.classify_image import (
    EfficientNetImageClassificationTool,
)
from server.src.service.llm.tool.definitions.classify_image_by_label import (
    ClIPViTClassifyImageByLabelTool,
)
from server.src.service.llm.tool.definitions.link_prediction import (
    KnowledgeGraphLinkPredictionULTRATool,
)
from server.src.service.llm.tool.definitions.preview_csv_media import (
    PreviewCSVMediaTool,
)
from server.src.service.llm.tool.definitions.publish_media import (
    PublishMediaForDisplayTool,
)
from server.src.service.llm.tool.definitions.sam import (
    ImageSegmentationTool,
)
from server.src.service.media_artifacts.s3 import S3Client


class ToolRegistry(BaseModel):
    r"""Registry of LangChain tools available to the multimodal agent.

    Constructs tool instances with shared infrastructure dependencies such as
    model weight paths, S3 access, and global configuration.

    Args:
        pretrain_models_path (Path): Directory for downloaded expert model weights.
        s3_client (S3Client): S3 client for tools that publish media artifacts.
        global_config (GlobalConfig): Application configuration for tool setup.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    pretrain_models_path: Path
    s3_client: S3Client
    global_config: GlobalConfig

    def get_tools(self) -> List[BaseToolDefinition]:
        r"""Return configured tool instances for agent invocation.

        Returns:
            List[BaseToolDefinition]: Segmentation, audio transcription, and media
                publishing tools.
        """
        return [
            ImageSegmentationTool(pretrain_models_path=self.pretrain_models_path),
            PublishMediaForDisplayTool(
                s3_client=self.s3_client,
                published_media_s3_prefix=self.global_config.published_media_s3_prefix,
            ),
            AudioToTextTool(pretrain_models_path=self.pretrain_models_path),
            ClIPViTClassifyImageByLabelTool(
                pretrain_models_path=self.pretrain_models_path
            ),
            EfficientNetImageClassificationTool(
                pretrain_models_path=self.pretrain_models_path
            ),
            PreviewCSVMediaTool(),
            BuildGraphFromCSVTool(),
            KnowledgeGraphLinkPredictionULTRATool(
                pretrain_models_path=self.pretrain_models_path,
            ),
        ]
