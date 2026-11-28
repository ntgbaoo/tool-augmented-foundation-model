from pathlib import Path
from typing import List

from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, ConfigDict

from chatbot.src.global_config import GlobalConfig
from chatbot.src.service.graph.networkX_api_client import NetworkXAPIClient
from chatbot.src.service.llm.tool.definitions.audio_to_text import AudioToTextTool
from chatbot.src.service.llm.tool.definitions.base import BaseToolDefinition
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
from chatbot.src.service.llm.tool.definitions.sam import (
    ImageSegmentationTool,
)
from chatbot.src.service.media_artifacts.s3 import S3Client
from chatbot.src.service.postgres.networkX_function_doc_vector_store import (
    NetworkXFunctionDocVectorStorePostgres,
)


class ToolRegistry(BaseModel):
    r"""Registry of LangChain tools available to the multimodal agent.

    Constructs tool instances with shared infrastructure dependencies such as
    model weight paths, S3 access, and global configuration.

    Args:
        pretrain_models_path (Path): Directory for downloaded expert model weights.
        s3_client (S3Client): S3 client for tools that publish media artifacts.
        global_config (GlobalConfig): Application configuration for tool setup.
        networkX_function_doc_vector_store (NetworkXFunctionDocVectorStorePostgres):
            Index searched by the NetworkX function discovery tool.
        embedding_model (Embeddings): Embedder for that discovery tool.
        networkX_api_client (NetworkXAPIClient): Allowlisted NetworkX executor
            used by ``networkX_function_executer``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    pretrain_models_path: Path
    s3_client: S3Client
    global_config: GlobalConfig
    networkX_function_doc_vector_store: NetworkXFunctionDocVectorStorePostgres
    embedding_model: Embeddings
    networkX_api_client: NetworkXAPIClient

    def get_tools(self) -> List[BaseToolDefinition]:
        r"""Return configured tool instances for agent invocation.

        Returns:
            List[BaseToolDefinition]: Expert tools including NetworkX discovery
                and execution.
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
            GetNetworkXRelevantFunctionTool(
                networkX_function_doc_vector_store=(
                    self.networkX_function_doc_vector_store
                ),
                embedding_model=self.embedding_model,
            ),
            NetworkXExecuteTool(networkX_api_client=self.networkX_api_client),
        ]
