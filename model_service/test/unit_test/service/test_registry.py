import pytest

from model_service.src.service.model.model_definition.base import BaseRegisteredModel
from model_service.src.service.model.registry import ModelRegistry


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
