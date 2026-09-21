import io
import logging
from pathlib import Path
from typing import Any, List, Type

import torch
from huggingface_hub import snapshot_download
from langchain_core.messages import ToolMessage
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
from transformers import CLIPModel, CLIPProcessor


class ClIPViTClassifyImageByLabelInput(RuntimeAwareToolInput):
    r"""Input schema for CLIP zero-shot classification against user-supplied labels.

    Args:
        image_id (str): Runtime media ID of the image to classify.
        candidate_labels (List[str]): User-facing options to score (the tool appends
            ``others`` automatically as a fallback — do not include it in this list).
    """

    image_id: str = Field(
        description=(
            'The id of the image within global context to classify. Must be an '
            'image artifact from <available_media>.'
        ),
        min_length=1,
    )
    candidate_labels: List[str] = Field(
        description=(
            'Candidate class names from the user\'s question (e.g. ["invoice", "receipt"] '
            'or ["cat", "dog"]). Do not include "others" — the tool always appends '
            '"others" at inference so CLIP can select it when the image does not fit '
            'any supplied option. Do not invent labels the user did not imply. '
            'Requires at least two user-supplied labels when comparing options.'
        ),
        min_length=2,
    )


class ClIPViTClassifyImageByLabelOutput(BaseModel):
    r"""Structured tool output for CLIP label classification.

    Args:
        predicted_label (str): Best-matching label for the image, including
            ``others`` when none of the supplied options fit well.
        confidence (float): Softmax probability CLIP assigned to ``predicted_label``
            over ``candidate_labels`` plus the tool-added ``others`` label (0.0–1.0).
    """

    predicted_label: str = Field(
        description=(
            'The highest-scoring label among candidate_labels plus the tool-added '
            'fallback label "others".'
        ),
        min_length=1,
    )
    confidence: float = Field(
        description=(
            'CLIP softmax score for predicted_label among all scored labels '
            '(user candidate_labels plus "others"). Higher values mean a stronger '
            'relative match; low scores may indicate ambiguity or that "others" fits best.'
        ),
        ge=0.0,
        le=1.0,
    )


DEFAULT_CLIP_VIT_IMAGE_CLASSIFICATION_MODEL_ID = 'openai/clip-vit-base-patch32'


class ClIPViTClassifyImageByLabelTool(BaseToolDefinition):
    r"""Classify one image by matching it to a supplied list of text labels (CLIP ViT-B/32).

    Uses zero-shot CLIP scoring — not fixed ImageNet categories. The orchestrator passes
    ``candidate_labels`` from the user's request; at inference the tool always adds
    ``others`` so CLIP can reject all named options when none match the image.

    Args:
        pretrain_models_path (Path): Directory containing downloaded CLIP weights.
    """

    name: str = 'classify_image_by_label'
    description: str = """
        Call when the user asks to classify one image among specific options they named
        (e.g. "is this a cat or a dog?", "invoice vs receipt"). Pass a single image_id
        and candidate_labels from the user's question (without "others" — added
        automatically). If the image matches none of the options, the result may be
        "others"; explain that to the user and suggest imagenet_classification if
        they need a specific object name. For multiple images, call this tool once
        per image_id.

        Do NOT use for open-ended "what is in this image?" with no named options.

        Do NOT call when:
        - The user wants general object identification with no named options → use
          imagenet_classification (EfficientNet, 1000 fixed classes) instead.
        - The user wants segmentation or regions → use image_segmentation instead.
    """

    args_schema: Type[BaseModel] = ClIPViTClassifyImageByLabelInput

    pretrain_models_path: Path = Field(
        description='The path to the pretrain models directory.',
    )

    _model: Any = PrivateAttr(default=None)
    _processor: Any = PrivateAttr(default=None)
    _weights_path: Path = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        self.pretrain_models_path.mkdir(parents=True, exist_ok=True)
        model_dir = (
            self.pretrain_models_path
            / self.name
            / DEFAULT_CLIP_VIT_IMAGE_CLASSIFICATION_MODEL_ID.replace('/', '--')
        )
        self._weights_path = model_dir
        if not (model_dir / 'config.json').exists():
            snapshot_download(
                repo_id=DEFAULT_CLIP_VIT_IMAGE_CLASSIFICATION_MODEL_ID,
                local_dir=str(model_dir),
            )
        device = get_device()
        self._processor = CLIPProcessor.from_pretrained(str(model_dir))
        self._model = CLIPModel.from_pretrained(str(model_dir))
        self._model.to(device)
        self._model.eval()

    def execute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        logging.info(f'{self.__class__.__name__} executing with input: {kwargs}')
        media_repository = runtime.context.media_repository
        input = ClIPViTClassifyImageByLabelInput.model_validate(kwargs)
        input.candidate_labels.append('others')
        device = get_device()
        self._model.to(device)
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

        logging.info(
            f'{self.__class__.__name__} Starting CLIP classification for image id '
            f'{input.image_id} with labels {input.candidate_labels}.'
        )
        image = Image.open(io.BytesIO(media.data)).convert('RGB')

        inputs = self._processor(
            text=input.candidate_labels,
            images=image,
            return_tensors='pt',
            padding=True,
        ).to(device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0]
        best_idx = probs.argmax().item()
        prediction = input.candidate_labels[best_idx]

        response = f"""
            Image {input.image_id} is predicted to be {prediction} with confidence {probs[best_idx].item()}
        """

        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content=response,
                        tool_call_id=runtime.tool_call_id,
                        artifact=ClIPViTClassifyImageByLabelOutput(
                            predicted_label=prediction,
                            confidence=probs[best_idx].item(),
                        ),
                    )
                ],
            }
        )
