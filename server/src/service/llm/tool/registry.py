from pathlib import Path
from typing import List

from pydantic import BaseModel, Field
from server.src.service.llm.tool.definitions.base import BaseToolDefinition
from server.src.service.llm.tool.definitions.sam import (
    ImageSegmentationTool,
)


class ToolRegistry(BaseModel):
    """Registry for tools."""

    pretrain_models_path: Path = Field(
        description='The path to the pretrain models.',
    )

    def get_tools(self) -> List[BaseToolDefinition]:
        return [ImageSegmentationTool(pretrain_models_path=self.pretrain_models_path)]
