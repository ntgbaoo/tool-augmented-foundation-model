import io
import logging
from pathlib import Path
from typing import Any, Type

import torch
from huggingface_hub import snapshot_download
from langchain_core.messages.tool import ToolMessage
from langchain_core.tools import ToolException
from langgraph.types import Command
from PIL import Image
from pydantic import BaseModel, Field, PrivateAttr
from server.src.dto.request.media import Media, MediaKind
from server.src.service.llm.tool.definitions.base import (
    BaseToolDefinition,
    RuntimeAwareToolInput,
    ToolExecutionRuntime,
)
from server.src.utils.torch_util import get_device
from transformers import AutoImageProcessor, AutoModelForImageClassification

DEFAULT_EFFICIENT_NET_MODEL_ID = 'google/efficientnet-b0'


class EfficientNetImageClassificationInput(RuntimeAwareToolInput):
    r"""Input schema for open-ended ImageNet classification (EfficientNet-B0).

    Args:
        image_id (str): Runtime media ID of the image to classify.
    """

    image_id: str = Field(
        description=(
            'The id of the image within global context to classify. Must be an '
            'image artifact from <available_media>.'
        ),
        min_length=1,
    )


class EfficientNetImageClassificationOutput(BaseModel):
    r"""Structured tool output for ImageNet top-1 classification.

    Args:
        predicted_label (str): Human-readable ImageNet class name for the image.
        confidence (float): Softmax probability for ``predicted_label`` among
            ImageNet classes (0.0–1.0).
    """

    predicted_label: str = Field(
        description=(
            'Top-1 ImageNet class name from EfficientNet-B0 (e.g. a common object '
            'or animal name). Wording comes from the pretrained label map, not from '
            "the user's phrasing."
        ),
        min_length=1,
    )
    confidence: float = Field(
        description=(
            'Model softmax score for predicted_label over ImageNet classes. '
            'Higher values indicate a stronger top-1 prediction; low values may '
            'mean the scene is ambiguous or out-of-distribution for ImageNet.'
        ),
        ge=0.0,
        le=1.0,
    )


class EfficientNetImageClassificationTool(BaseToolDefinition):
    r"""Open-ended image classification with ImageNet EfficientNet-B0.

    Predicts a single ImageNet label for ``image_id`` without user-supplied
    candidate labels. Complements ``classify_image_by_label`` (CLIP with named options).

    Args:
        pretrain_models_path (Path): Directory containing downloaded EfficientNet weights.
    """

    name: str = 'classify_image'
    description: str = """
        Identify what is in one image using ImageNet-trained EfficientNet-B0 (~1000
        fixed class names). Use for open-ended questions ("what is this?", "what kind
        of animal is in the photo?") when the user did not give a short list of options
        to choose from. Pass image_id from <available_media>. Returns predicted_label
        and confidence. Explain results in plain language; ImageNet names can be jargon.
        For multiple images, call once per image_id.

        Do NOT use when the user compares specific labels they named (cat vs dog,
        invoice vs receipt) → use classify_image_by_label instead. Do NOT use for
        masks or regions → use image_segmentation.
    """
    args_schema: Type[BaseModel] = EfficientNetImageClassificationInput
    pretrain_models_path: Path = Field(
        description='The path to the pretrain models directory.',
    )

    _image_processor: Any = PrivateAttr(default=None)
    _model: Any = PrivateAttr(default=None)
    _id2label: dict[int, str] = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        self.pretrain_models_path.mkdir(parents=True, exist_ok=True)
        model_dir = (
            self.pretrain_models_path
            / self.name
            / DEFAULT_EFFICIENT_NET_MODEL_ID.replace('/', '--')
        )

        if not (model_dir / 'config.json').exists():
            snapshot_download(
                repo_id=DEFAULT_EFFICIENT_NET_MODEL_ID,
                local_dir=str(model_dir),
            )
        device = get_device()
        self._image_processor = AutoImageProcessor.from_pretrained(str(model_dir))
        self._model = AutoModelForImageClassification.from_pretrained(str(model_dir))
        self._model.to(device)
        self._model.eval()

    def execute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        logging.info(f'{self.__class__.__name__} executing with input: {kwargs}')
        input = EfficientNetImageClassificationInput.model_validate(kwargs)
        media_repository = runtime.context.media_repository
        device = get_device()

        media: Media | None = media_repository.get_media_artifact(input.image_id)

        if media is None:
            logging.warning(
                f'{self.__class__.__name__} Caller provided image id {input.image_id} '
                'but it was not found in media repository.'
            )
            raise ToolException(
                f'Image with id {input.image_id} not found in media repository.'
                f'Please select an image from this list: {media_repository.get_media_ids_by_kind(MediaKind.IMAGE)}'
            )

        if media.kind != MediaKind.IMAGE:
            logging.warning(
                f'{self.__class__.__name__} Caller provided image id {input.image_id} '
                'but it is not an image.'
            )
            raise ToolException(
                f'Media with id {input.image_id} is not an image.'
                f'Please select an image from this list: {media_repository.get_media_ids_by_kind(MediaKind.IMAGE)}'
            )

        image = Image.open(io.BytesIO(media.data)).convert('RGB')

        inputs = self._image_processor(images=image, return_tensors='pt').to(device)

        with torch.no_grad():
            logits = self._model(**inputs).logits
        probs = logits.softmax(dim=-1)[0]
        scores, indices = probs.topk(1)
        score, index = scores[0].item(), indices[0].item()

        id_to_human_readable_label_mapping = self._model.config.id2label
        predicted_label = id_to_human_readable_label_mapping[index]

        response = f"""
            Image {input.image_id} is predicted to be {predicted_label} with confidence {score}
        """

        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content=response,
                        tool_call_id=runtime.tool_call_id,
                        artifact=EfficientNetImageClassificationOutput(
                            predicted_label=predicted_label,
                            confidence=score,
                        ),
                    )
                ],
            }
        )
