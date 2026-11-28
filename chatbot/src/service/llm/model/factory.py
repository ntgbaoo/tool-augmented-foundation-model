from typing import Protocol, TypeVar, runtime_checkable

from langchain_core.language_models.chat_models import BaseChatModel

from chatbot.src.exception.llm_exception import LLMUnsupportedProviderException
from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.model.model_spec import LLMModelProvider, LLMModelSpec
from chatbot.src.service.llm.model.providers.base import BaseLLMProvider

TLLMProvider = TypeVar('TLLMProvider', bound=type[BaseLLMProvider])

_LLM_PROVIDERS: dict[LLMModelProvider, BaseLLMProvider] = {}


@runtime_checkable
class LLMProviderProtocol(Protocol):
    r"""Structural type for classes registered via ``llm``."""

    @property
    def provider(self) -> LLMModelProvider: ...

    def build_model(
        self,
        model_spec: LLMModelSpec,
        credentials: LLMCredentials,
    ) -> BaseChatModel: ...


def llm(cls: TLLMProvider) -> TLLMProvider:
    r"""Register an LLM provider class for its ``provider`` enum value.

    Args:
        cls (type[BaseLLMProvider]): Provider class to instantiate and register.

    Returns:
        type[BaseLLMProvider]: The same class, unchanged.

    Raises:
        TypeError: If the instance does not satisfy ``LLMProviderProtocol``.
    """
    impl = cls()
    if not isinstance(impl, LLMProviderProtocol):
        raise TypeError(f'{cls.__name__} does not implement LLMProviderProtocol')
    _LLM_PROVIDERS[impl.provider] = impl
    return cls


def create_chat_model(
    spec: LLMModelSpec,
    credentials: LLMCredentials,
) -> BaseChatModel:
    r"""Chat model factory for the application.

    Args:
        spec (LLMModelSpec): Model provider, name, and generation parameters.
        credentials (LLMCredentials): Provider API keys.

    Returns:
        BaseChatModel: Chat model.

    Raises:
        LLMUnsupportedProviderException: If ``spec.provider`` is not registered.
    """
    import chatbot.src.service.llm.model.providers.gemini as _gemini  # noqa: F401

    try:
        provider = _LLM_PROVIDERS[spec.provider]
    except KeyError as e:
        raise LLMUnsupportedProviderException(
            f'create_chat_model: Unsupported LLM provider: {spec.provider}',
        ) from e
    return provider.build_model(spec, credentials)
