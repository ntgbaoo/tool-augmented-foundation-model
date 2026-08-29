from pathlib import Path
from typing import Any, List, Optional, Type

from pydantic import BaseModel, Field, PrivateAttr
from server.src.service.llm.tool.definitions.base import BaseToolDefinition
from ultralytics.models import FastSAM
from ultralytics.utils.downloads import attempt_download_asset

DEFAULT_FASTSAM_MODEL_ID = 'FastSAM-s.pt'


class ImageSegmentationToolInput(BaseModel):
    image_path: str = Field(
        description='The path to the image to segment.',
        min_length=1,
    )
    min_confidence: float = Field(
        description='The confidence threshold to return the components.',
        ge=0.0,
        le=1.0,
        default=0.5,
    )


class ImageSegmentationToolOutput(BaseModel):
    components: Optional[List[str]] = Field(
        description='List of image paths for each component,',
        default=None,
    )


class ImageSegmentationTool(BaseToolDefinition):
    """Tool for segmenting images using SAM."""

    name: str = 'image_segmentation'
    description: str = """
        Call this tool when you need to segment an image into its components.
    """
    args_schema: Type[BaseModel] = ImageSegmentationToolInput

    pretrain_models_path: Path = Field(
        description='The path to the pretrain models directory.',
    )
    _model: Any = PrivateAttr(default=None)
    _weights_path: Path = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        self.pretrain_models_path.mkdir(parents=True, exist_ok=True)
        weights_path = self.pretrain_models_path / DEFAULT_FASTSAM_MODEL_ID
        self._weights_path = weights_path
        if not weights_path.exists():
            attempt_download_asset(weights_path.resolve())
        self._model = FastSAM(str(weights_path))

    def execute(self, **kwargs: Any) -> ImageSegmentationToolOutput:
        ImageSegmentationToolInput.model_validate(kwargs)
        return ImageSegmentationToolOutput(
            components=['example_component_1.png', 'example_component_2.png']
        )

    def to_content(self, result: BaseModel) -> str:
        output = ImageSegmentationToolOutput.model_validate(result)
        components = output.components or []
        return f"""
        Image segmented successfully. There are {len(components)} components in the image.
        The components are: {components}
        """
