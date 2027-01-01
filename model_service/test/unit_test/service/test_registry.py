import pytest

from model_service.src.service.model.model_definition.base import BaseRegisteredModel
from model_service.src.service.model.model_definition.efficientnet.EfficientNet import (
    EfficientNetFinetuneRequest,
    EfficientNetFinetuneResponse,
    EfficientNetInferenceRequest,
)
from model_service.src.service.model.registry import (
    DEFAULT_MODEL_REGISTRY,
    ModelRegistry,
)


class TinyModel(BaseRegisteredModel):
    @classmethod
    def get_model_id(cls) -> str:
        return 'tiny'


def test_registry_returns_registered_class() -> None:
    registry = ModelRegistry()
    registry.register(TinyModel)

    assert registry.get('tiny') is TinyModel
    assert registry.get_registered_model() == [TinyModel]


def test_registry_rejects_duplicate_model_id() -> None:
    registry = ModelRegistry()
    registry.register(TinyModel)

    with pytest.raises(ValueError, match='already registered'):
        registry.register(TinyModel)


def test_registry_rejects_unknown_model_id() -> None:
    with pytest.raises(KeyError, match='Unknown model'):
        ModelRegistry().get('missing')


def test_default_registry_builds_finetune_unions() -> None:
    assert DEFAULT_MODEL_REGISTRY.finetune_request_union is (
        EfficientNetFinetuneRequest
    )
    assert DEFAULT_MODEL_REGISTRY.finetune_response_union is (
        EfficientNetFinetuneResponse
    )
    assert DEFAULT_MODEL_REGISTRY.inference_request_union is (
        EfficientNetInferenceRequest
    )


def test_finetune_union_requires_registered_models() -> None:
    with pytest.raises(ValueError, match='No inference models are registered'):
        _ = ModelRegistry().finetune_request_union
