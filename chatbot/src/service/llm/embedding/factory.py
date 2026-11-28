from typing import Protocol, TypeVar, runtime_checkable

from langchain_core.embeddings import Embeddings

from chatbot.src.exception.llm_exception import (
    EmbeddingModelUnsupportedProviderException,
)
from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.embedding.model_spec import (
    EmbeddingModelProvider,
    EmbeddingModelSpec,
)
from chatbot.src.service.llm.embedding.provider.base import BaseEmbeddingModelProvider

TEmbeddingModel = TypeVar('TEmbeddingModel', bound=type[BaseEmbeddingModelProvider])

_EMBEDDING_MODELS: dict[EmbeddingModelProvider, BaseEmbeddingModelProvider] = {}


@runtime_checkable
class EmbeddingModelProtocol(Protocol):
    r"""Structural type for classes registered via ``embedding_model``."""

    @property
    def provider(self) -> EmbeddingModelProvider: ...

    def build_embedding_model(
        self,
        spec: EmbeddingModelSpec,
        credentials: LLMCredentials,
    ) -> Embeddings: ...


def embedding_model(cls: TEmbeddingModel) -> TEmbeddingModel:
    r"""Register an embedding provider class for its ``provider`` enum value.

    Args:
        cls (type[BaseEmbeddingModelProvider]): Provider class to instantiate
            and register.

    Returns:
        type[BaseEmbeddingModelProvider]: The same class, unchanged.

    Raises:
        TypeError: If ``cls`` is not a ``BaseEmbeddingModelProvider`` subclass or
            instance does not satisfy ``EmbeddingModelProtocol``.
    """
    if not isinstance(cls, type) or not issubclass(cls, BaseEmbeddingModelProvider):
        raise TypeError(f'{cls!r} must subclass BaseEmbeddingModelProvider')
    impl = cls()
    if not isinstance(impl, EmbeddingModelProtocol):
        raise TypeError(f'{cls.__name__} does not implement EmbeddingModelProtocol')
    _EMBEDDING_MODELS[impl.provider] = impl
    return cls


def create_embeddings(
    spec: EmbeddingModelSpec,
    credentials: LLMCredentials,
) -> Embeddings:
    r"""Build a LangChain embeddings client for the given spec.

    Args:
        spec (EmbeddingModelSpec): Embedding provider and model id.
        credentials (LLMCredentials): Provider API keys.

    Returns:
        Embeddings: LangChain embeddings implementation.

    Raises:
        EmbeddingModelUnsupportedProviderException: If ``spec.provider`` is not
            registered.
    """
    import chatbot.src.service.llm.embedding.provider.gemini as _gemini  # noqa: F401

    try:
        provider = _EMBEDDING_MODELS[spec.provider]
    except KeyError as e:
        raise EmbeddingModelUnsupportedProviderException(
            f'create_embeddings: Unsupported embedding provider: {spec.provider}',
        ) from e
    return provider.build_embedding_model(spec, credentials)
