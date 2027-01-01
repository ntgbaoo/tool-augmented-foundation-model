import logging
import tarfile
import tempfile
import threading
from pathlib import Path
from typing import Any, ClassVar, Literal

import torch
from huggingface_hub import snapshot_download
from pydantic import Field
from transformers import AutoImageProcessor, AutoModelForImageClassification

from model_service.src.service.model.model_definition.base import (
    BaseRegisteredModel,
    FinetuneRequestBase,
    FinetuneResponseBase,
    InferenceRequestBase,
    InferenceResponseBase,
)
from model_service.src.service.model.registry import register_model
from model_service.src.service.model.s3_model_weight_resolver import (
    S3ModelWeightResolver,
)
from model_service.src.service.s3.s3_client import S3Client
from model_service.src.service.sagemaker.sagemaker_client import SageMakerClient
from model_service.src.utils.image_util import decode_image
from model_service.src.utils.torch_util import get_device

MODEL_ID = 'google/efficientnet-b0'
MODEL_PACKAGE_GROUP = 'tafm-efficientnet-b0'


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


class EfficientNetFinetuneRequest(FinetuneRequestBase):
    """Fine-tune request for EfficientNet-B0."""

    model_id: Literal[MODEL_ID] = Field(  # type: ignore[valid-type]
        default=MODEL_ID,
        description='Model id',
    )
    model_package_group: str = Field(
        default=MODEL_PACKAGE_GROUP,
        description='SageMaker model package group for EfficientNet-B0',
        min_length=1,
    )


class EfficientNetFinetuneResponse(FinetuneResponseBase):
    """Fine-tune job accepted for EfficientNet-B0."""

    model_id: Literal[MODEL_ID] = Field(  # type: ignore[valid-type]
        default=MODEL_ID,
        description='Model id',
    )


@register_model
class EfficientNet(BaseRegisteredModel):
    """ImageNet classification with EfficientNet-B0 weights.

    ``s3_key`` is loaded from this model's S3 bucket. Before every inference,
    ``S3ModelWeightResolver`` syncs the latest weights into the local registry
    and the in-memory model is reloaded when those files change.
    """

    s3_client: S3Client = Field(description='S3 client used to download the image')
    sagemaker_client: SageMakerClient = Field(
        description='SageMaker client used to submit fine-tune jobs',
    )
    s3_model_weight_resolver: S3ModelWeightResolver = Field(
        description='Resolves the latest local model weights before inference',
    )
    root_s3_sagemaker_submit_directory: str = Field(
        description='S3 URI prefix for uploaded SageMaker training scripts',
    )

    _loaded_models: ClassVar[dict[str, tuple[Any, Any, torch.device, float]]] = {}
    _load_lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def get_model_id(cls) -> str:
        """Return the Hugging Face id for EfficientNet-B0."""
        return MODEL_ID

    @classmethod
    def get_sagemaker_finetune_script_path(cls) -> Path:
        """Return the local SageMaker fine-tune script for this model."""
        return Path(__file__).resolve().with_name('sagemaker_finetune.py')

    @classmethod
    def get_inference_request_model(cls) -> type[EfficientNetInferenceRequest]:
        """Return the request model for this classifier."""
        return EfficientNetInferenceRequest

    @classmethod
    def get_inference_response_model(cls) -> type[EfficientNetInferenceResponse]:
        """Return the response model for this classifier."""
        return EfficientNetInferenceResponse

    @classmethod
    def get_finetune_request_model(cls) -> type[EfficientNetFinetuneRequest]:
        """Return the fine-tune request model for this classifier."""
        return EfficientNetFinetuneRequest

    @classmethod
    def get_finetune_response_model(cls) -> type[EfficientNetFinetuneResponse]:
        """Return the fine-tune response model for this classifier."""
        return EfficientNetFinetuneResponse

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
        model, image_processor, device = self._get_model()
        image_bytes = self.s3_client.get_object_bytes(data.s3_key)
        image = decode_image(image_bytes)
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

    def finetune(
        self, data: EfficientNetFinetuneRequest
    ) -> EfficientNetFinetuneResponse:
        """Submit a SageMaker fine-tune job and return the job name.

        Args:
            data: Fine-tune request with job name, hyperparameters, and SageMaker config.

        Returns:
            EfficientNetFinetuneResponse: Model id and the submitted job name.
        """
        training_script_path = self.get_sagemaker_finetune_script_path()
        submit_key = f'{self._submit_directory_key()}/{data.job_name}/sourcedir.tar.gz'
        archive_path = self._build_sourcedir_archive(training_script_path)
        self._sync_model_weights()
        try:
            self.s3_client.upload_file(submit_key, archive_path)
        finally:
            archive_path.unlink(missing_ok=True)

        self.sagemaker_client.create_training_job(
            training_job_name=data.job_name,
            training_job_config=data.sagemaker_training_job_config,
            training_hyperparameters=data.hyperparameters,
            training_script=training_script_path.name,
            tags={
                'model_id': data.model_id,
                'model_package_group': data.model_package_group,
                'approval_status': (
                    data.sagemaker_training_job_config.approval_status.value
                ),
            },
        )
        return EfficientNetFinetuneResponse(
            model_id=self.get_model_id(),
            job_name=data.job_name,
        )

    def _submit_directory_key(self) -> str:
        """Return the S3 object-key prefix for the submit directory."""
        root = self.root_s3_sagemaker_submit_directory.strip().rstrip('/')
        if root.startswith('s3://'):
            path = root[len('s3://') :]
            _, _, key_prefix = path.partition('/')
            return key_prefix
        return root.strip('/')

    @staticmethod
    def _build_sourcedir_archive(training_script_path: Path) -> Path:
        """Package the training script as a SageMaker sourcedir.tar.gz archive."""
        archive_file = tempfile.NamedTemporaryFile(suffix='.tar.gz', delete=False)
        archive_path = Path(archive_file.name)
        archive_file.close()
        with tarfile.open(archive_path, 'w:gz') as archive:
            archive.add(training_script_path, arcname=training_script_path.name)
            requirements_path = training_script_path.with_name('requirements.txt')
            if requirements_path.is_file():
                archive.add(requirements_path, arcname='requirements.txt')
        return archive_path

    def _sync_model_weights(self) -> Path:
        """Sync the latest registry weights locally and return that directory."""
        weights_dir = Path(
            self.s3_model_weight_resolver.compute_model_local_path(self.get_model_id())
        )
        weights_dir.mkdir(parents=True, exist_ok=True)
        logging.info(
            '%s resolving model weights for %s',
            self.__class__.__name__,
            self.get_model_id(),
        )
        self.s3_model_weight_resolver.resolve_model_weight(
            init_weight=self._init_base_weights,
            model_id=self.get_model_id(),
        )
        return weights_dir

    def _init_base_weights(self) -> None:
        """Download the base Hugging Face weights into the local registry path."""
        local_dir = self.s3_model_weight_resolver.compute_model_local_path(
            self.get_model_id()
        )
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=local_dir,
        )

    def _get_model(self) -> tuple[Any, Any, torch.device]:
        """Return a classifier loaded from the latest resolved weights."""
        with EfficientNet._load_lock:
            weights_dir = self._sync_model_weights()
            cache_key = str(weights_dir.resolve())
            current_mtime = self._weights_mtime(weights_dir)
            cached = EfficientNet._loaded_models.get(cache_key)
            if cached is not None and cached[3] == current_mtime:
                return cached[0], cached[1], cached[2]

            logging.info(
                '%s loading local weights from %s',
                self.__class__.__name__,
                weights_dir,
            )
            model, image_processor, device = self._load_model_weights(weights_dir)
            EfficientNet._loaded_models[cache_key] = (
                model,
                image_processor,
                device,
                current_mtime,
            )
            return model, image_processor, device

    def _load_model_weights(self, weights_dir: Path) -> tuple[Any, Any, torch.device]:
        """Load classifier weights from the local registry directory."""
        device = get_device()
        image_processor = AutoImageProcessor.from_pretrained(str(weights_dir))
        model = AutoModelForImageClassification.from_pretrained(str(weights_dir))
        model.to(device)
        model.eval()
        return model, image_processor, device

    @staticmethod
    def _weights_mtime(weights_dir: Path) -> float:
        """Return the newest modification time among local weight files."""
        if not weights_dir.exists():
            return -1.0
        mtimes = [weights_dir.stat().st_mtime]
        mtimes.extend(
            path.stat().st_mtime for path in weights_dir.rglob('*') if path.is_file()
        )
        return max(mtimes)

    @staticmethod
    def _label_name(model: Any, index: int) -> str:
        """Return the ImageNet label for a class index."""
        labels = model.config.id2label
        if index in labels:
            return str(labels[index])
        return str(labels[str(index)])
