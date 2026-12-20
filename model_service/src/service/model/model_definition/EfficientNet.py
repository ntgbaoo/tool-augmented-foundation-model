import logging
import threading
from pathlib import Path
from typing import Any, ClassVar, Literal

import torch
from huggingface_hub import snapshot_download
from pydantic import Field
from transformers import AutoImageProcessor, AutoModelForImageClassification

from model_service.src.service.model.model_definition.base import (
    BaseRegisteredModel,
    InferenceRequestBase,
    InferenceResponseBase,
)
from model_service.src.service.model.registry import register_model
from model_service.src.service.s3.s3_client import S3Client
from model_service.src.utils.image_util import decode_image
from model_service.src.utils.torch_util import get_device

MODEL_ID = 'google/efficientnet-b0'


class EfficientNetInferenceRequest(InferenceRequestBase):
    """Image classification request for EfficientNet-B0."""

    model_id: Literal[MODEL_ID] = Field(  # type: ignore[valid-type]
        default=MODEL_ID,
        description='Model id',
    )
    s3_key: str = Field(
        description='S3 object key of the image to classify',
        min_length=1,
    )


class EfficientNetInferenceResponse(InferenceResponseBase):
    """Top-1 ImageNet prediction from EfficientNet-B0."""

    model_id: Literal[MODEL_ID] = Field(  # type: ignore[valid-type]
        default=MODEL_ID,
        description='Model id',
    )
    predicted_label: str = Field(
        description='Predicted ImageNet label',
        min_length=1,
    )
    confidence: float = Field(
        description='Softmax probability for predicted_label',
        ge=0.0,
        le=1.0,
    )


@register_model
class EfficientNet(BaseRegisteredModel):
    """ImageNet classification with local EfficientNet-B0 weights.

    ``s3_key`` is loaded from this model's S3 bucket. Weights are read from
    ``pretrain_models_path`` and downloaded there only when ``config.json``
    is missing.
    """

    s3_client: S3Client = Field(description='S3 client used to download the image')
    pretrain_models_path: Path = Field(
        description='The path to the pretrain models directory.',
    )

    _loaded_models: ClassVar[dict[str, tuple[Any, Any, torch.device]]] = {}
    _load_lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def get_model_id(cls) -> str:
        """Return the Hugging Face id for EfficientNet-B0."""
        return MODEL_ID

    @classmethod
    def get_inference_request_model(cls) -> type[EfficientNetInferenceRequest]:
        """Return the request model for this classifier."""
        return EfficientNetInferenceRequest

    @classmethod
    def get_inference_response_model(cls) -> type[EfficientNetInferenceResponse]:
        """Return the response model for this classifier."""
        return EfficientNetInferenceResponse

    def invoke(
        self, data: EfficientNetInferenceRequest
    ) -> EfficientNetInferenceResponse:
        r"""Classify one image stored on S3.

        Args:
            data: Inference request whose ``s3_key`` is the object key in this
                model's bucket.

        Returns:
            Top-1 ImageNet label and its softmax confidence.

        Raises:
            S3Exception: If the image cannot be downloaded.
            AppError: If the bytes are not a readable image.
        """
        logging.info(
            '%s classifying image key %s',
            self.__class__.__name__,
            data.s3_key,
        )
        image_bytes = self.s3_client.get_object_bytes(data.s3_key)
        image = decode_image(image_bytes)
        model, image_processor, device = self._get_model()
        inputs = image_processor(images=image, return_tensors='pt').to(device)

        with torch.no_grad():
            logits = model(**inputs).logits
        probs = logits.softmax(dim=-1)[0]
        scores, indices = probs.topk(1)
        score = float(scores[0].item())
        index = int(indices[0].item())
        predicted_label = self._label_name(model, index)

        logging.info(
            '%s predicted %s with confidence %.4f',
            self.__class__.__name__,
            predicted_label,
            score,
        )
        return EfficientNetInferenceResponse(
            model_id=self.get_model_id(),
            predicted_label=predicted_label,
            confidence=score,
        )

    def _weights_dir(self) -> Path:
        """Return the local directory for this model's weights."""
        return self.pretrain_models_path / MODEL_ID.replace('/', '--')

    def _get_model(self) -> tuple[Any, Any, torch.device]:
        """Return the cached classifier, processor, and device."""
        weights_dir = self._weights_dir()
        cache_key = str(weights_dir.resolve())
        cached = EfficientNet._loaded_models.get(cache_key)
        if cached is not None:
            return cached

        with EfficientNet._load_lock:
            cached = EfficientNet._loaded_models.get(cache_key)
            if cached is None:
                logging.info(
                    '%s loading local weights from %s',
                    self.__class__.__name__,
                    weights_dir,
                )
                cached = self._load_model_weights(weights_dir)
                EfficientNet._loaded_models[cache_key] = cached
            return cached

    def _load_model_weights(self, weights_dir: Path) -> tuple[Any, Any, torch.device]:
        """Load local weights, downloading them when ``config.json`` is missing."""
        self.pretrain_models_path.mkdir(parents=True, exist_ok=True)
        if not (weights_dir / 'config.json').exists():
            snapshot_download(
                repo_id=MODEL_ID,
                local_dir=str(weights_dir),
            )
        device = get_device()
        image_processor = AutoImageProcessor.from_pretrained(str(weights_dir))
        model = AutoModelForImageClassification.from_pretrained(str(weights_dir))
        model.to(device)
        model.eval()
        return model, image_processor, device

    @staticmethod
    def _label_name(model: Any, index: int) -> str:
        """Return the ImageNet label for a class index."""
        labels = model.config.id2label
        if index in labels:
            return str(labels[index])
        return str(labels[str(index)])
