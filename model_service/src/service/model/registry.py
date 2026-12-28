"""Registry of model classes and the request and response unions they declare."""

from typing import Annotated, Any, List, TypeVar, Union, cast

from pydantic import Field

from model_service.src.service.model.model_definition.base import (
    BaseRegisteredModel,
    FinetunableModel,
    InferencableModel,
)

TModel = TypeVar('TModel', bound=BaseRegisteredModel)


class ModelRegistry:
    """Maps a model id to its class and builds inference schema unions."""

    def __init__(self) -> None:
        self._model_registry: dict[str, type[BaseRegisteredModel]] = {}

    def register(self, model_cls: type[TModel]) -> None:
        """Register a model class under the id returned by ``get_model_id``."""
        model_id = model_cls.get_model_id()
        if not isinstance(model_id, str) or not model_id:
            raise ValueError(f'{model_cls.__name__} must return a model id')
        if model_id in self._model_registry:
            raise ValueError(f'Model already registered: {model_id}')
        self._model_registry[model_id] = model_cls

    def get(self, model_id: str) -> type[BaseRegisteredModel]:
        """Return the class registered under ``model_id``."""
        try:
            return self._model_registry[model_id]
        except KeyError as exc:
            raise KeyError(f'Unknown model: {model_id}') from exc

    def get_registered_model(self) -> List[type[BaseRegisteredModel]]:
        """Return the registered model classes."""
        return list(self._model_registry.values())

    @property
    def inference_request_union(self) -> Any:
        """Return every registered inference request model as one union."""
        _ensure_models_loaded()
        schemas = [
            model_cls.get_inference_request_model()
            for model_cls in self._select_inferencable_models()
        ]
        return _build_discriminated_union(schemas)

    @property
    def inference_response_union(self) -> Any:
        """Return every registered inference response model as one union."""
        _ensure_models_loaded()
        schemas = [
            model_cls.get_inference_response_model()
            for model_cls in self._select_inferencable_models()
        ]
        return _build_discriminated_union(schemas)

    def _select_inferencable_models(self) -> list[type[InferencableModel]]:
        """Return registered classes that can run inference."""
        return [
            cast(type[InferencableModel], model_cls)
            for model_cls in self._model_registry.values()
            if issubclass(model_cls, InferencableModel)
        ]

    @property
    def finetune_request_union(self) -> Any:
        """Return every registered finetune request model as one union."""
        _ensure_models_loaded()
        schemas = [
            model_cls.get_finetune_request_model()
            for model_cls in self._select_finetunable_models()
        ]
        return _build_discriminated_union(schemas)

    @property
    def finetune_response_union(self) -> Any:
        """Return every registered finetune response model as one union."""
        _ensure_models_loaded()
        schemas = [
            model_cls.get_finetune_response_model()
            for model_cls in self._select_finetunable_models()
        ]
        return _build_discriminated_union(schemas)

    def _select_finetunable_models(self) -> list[type[FinetunableModel]]:
        """Return registered classes that can be fine-tuned."""
        return [
            cast(type[FinetunableModel], model_cls)
            for model_cls in self._model_registry.values()
            if issubclass(model_cls, FinetunableModel)
        ]


def _ensure_models_loaded() -> None:
    """Import model modules so ``@register_model`` runs before a union is built."""
    import model_service.src.service.model  # noqa: F401


def _build_discriminated_union(model_types: list[Any]) -> Any:
    """Return one model type, or a union discriminated by ``model_id``."""
    if not model_types:
        raise ValueError('No inference models are registered')
    if len(model_types) == 1:
        return model_types[0]
    return Annotated[
        Union[tuple(model_types)],
        Field(discriminator='model_id'),
    ]


DEFAULT_MODEL_REGISTRY = ModelRegistry()


def register_model(model_cls: type[TModel]) -> type[TModel]:
    """Register ``model_cls`` on the default registry and return it unchanged."""
    DEFAULT_MODEL_REGISTRY.register(model_cls)
    return model_cls
