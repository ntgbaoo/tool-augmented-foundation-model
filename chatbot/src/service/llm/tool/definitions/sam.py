import io
import logging
from pathlib import Path
from typing import Any, List, Optional, Type

import numpy as np
from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException
from langgraph.types import Command
from PIL import Image
from pydantic import BaseModel, Field
from ultralytics.models import FastSAM
from ultralytics.utils.downloads import attempt_download_asset

from chatbot.src.dto.request.media import ImageMedia, Media, MediaKind
from chatbot.src.service.llm.tool.definitions.base import (
    ModelWeightToolDefinition,
    RuntimeAwareToolInput,
    ToolExecutionRuntime,
)
from chatbot.src.utils.torch_util import get_device

DEFAULT_FASTSAM_MODEL_ID = 'FastSAM-s.pt'
MIN_CONFIDENT_SCORE = 0.5


class ImageSegmentationToolInput(RuntimeAwareToolInput):
    r"""Input schema for the image segmentation tool.

    Args:
        image_id (str): Runtime media ID of the image to segment.
        top_k (Optional[int]): Maximum number of highest-confidence segments to
            return (1–10, default 5).
    """

    image_id: str = Field(
        description='The id of the image within global context to segment.',
        min_length=1,
    )
    top_k: Optional[int] = Field(
        description='The total number of segments with the highest confident score to return.',
        default=5,
        ge=1,
        le=10,
    )


class SegmentedImage(BaseModel):
    image: Media = Field(
        description='The segmented image.',
    )
    scores: float = Field(
        description='The confidence score of the segmented image.',
        ge=0.0,
        le=1.0,
    )


class ImageSegmentationToolOutput(BaseModel):
    components: Optional[List[SegmentedImage]] = Field(
        description='List of segmented images for each component.',
        default=None,
    )


class ImageSegmentationTool(ModelWeightToolDefinition):
    r"""Segment an image from the runtime media repository into components.

    Uses FastSAM on the image referenced by ``image_id``. Returns up to ``top_k``
    highest-confidence segments. New segment cutouts are added to the runtime
    media repository and returned as tool output.

    Args:
        pretrain_models_path (Path): Directory containing downloaded FastSAM weights.
    """

    name: str = 'image_segmentation'
    description: str = """
        Call this tool when you need to segment an image into its components.
    """
    args_schema: Type[BaseModel] = ImageSegmentationToolInput

    pretrain_models_path: Path = Field(
        description='The path to the pretrain models directory.',
    )

    def load_model_weights(self) -> Any:
        self.pretrain_models_path.mkdir(parents=True, exist_ok=True)
        weights_path = self.pretrain_models_path / self.name / DEFAULT_FASTSAM_MODEL_ID
        if not weights_path.exists():
            attempt_download_asset(weights_path.resolve())
        return FastSAM(str(weights_path))

    def execute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        logging.info(f'{self.__class__.__name__} executing with input: {kwargs}')
        media_repository = runtime.context.media_repository
        input = ImageSegmentationToolInput.model_validate(kwargs)
        media: Media | None = media_repository.get(input.image_id)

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
            f'{self.__class__.__name__} Starting segmentation for image id '
            f'{input.image_id} with top_k={input.top_k}.'
        )
        device = get_device()
        image = media.materialize()
        image_array = np.array(image)

        with self.use_model_weights() as model:
            model.to(device)
            batch_results = model(
                image_array,
                device=device,
                retina_masks=True,
                imgsz=1024,
                conf=MIN_CONFIDENT_SCORE,
                iou=0.9,
                verbose=False,
            )

            segments = batch_results[0]

            if segments.masks is not None:
                masks = segments.masks.data.cpu().numpy().astype(bool)
                boxes = segments.boxes.xyxy.cpu().numpy().astype(int)
                scores = segments.boxes.conf.cpu().numpy().astype(float)

                keep = np.argsort(scores)[::-1][: input.top_k]
            else:
                keep = np.empty(0, dtype=int)

            if len(keep) == 0 or not keep.any():
                logging.warning(
                    f'{self.__class__.__name__} No segments found for image id {input.image_id}.'
                )
                return Command(
                    update={
                        'messages': [
                            ToolMessage(
                                content=f'No segments found.',
                                tool_call_id=runtime.tool_call_id,
                            )
                        ],
                    }
                )

            masks = masks[keep]
            boxes = boxes[keep]
            scores = scores[keep]

            results = []
            new_media_ids = []
            response = f"""
            Image segmented successfully. There are {len(masks)} segments returned.

            The segments are:
            """

            for mask, box, score in zip(masks, boxes, scores):
                rgba = np.dstack([image_array, (mask * 255).astype(np.uint8)])
                x1, y1, x2, y2 = box
                cutout = rgba[y1:y2, x1:x2]

                buffer = io.BytesIO()
                Image.fromarray(cutout, mode='RGBA').save(buffer, format='PNG')
                segment_media = ImageMedia(
                    content_type='image/png',
                    data=buffer.getvalue(),
                )

                media_id = media_repository.add(segment_media)
                new_media_ids.append(media_id)

                results.append(
                    SegmentedImage(
                        image=segment_media,
                        scores=score,
                    )
                )
                response += f"""
                - Segment with image id {media_id} and confidence {score}
                """

            return Command(
                update={
                    'media_ids': new_media_ids,
                    'messages': [
                        ToolMessage(
                            content=response,
                            tool_call_id=runtime.tool_call_id,
                            artifact=ImageSegmentationToolOutput(components=results),
                        )
                    ],
                }
            )
