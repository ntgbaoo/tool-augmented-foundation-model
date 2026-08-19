import logging

from langchain_core.language_models.chat_models import BaseChatModel
from server.src.exception.llm_exception import LLMUnsupportedProviderException
from server.src.service.llm.credentials import LLMCredentials
from server.src.service.llm.model.model_hyperparameters import ModelProvider, ModelSpec
from server.src.service.llm.model.providers.base import BaseLLMProvider
from server.src.service.llm.model.providers.gemini import GeminiLLMProvider

_PROVIDERS: dict[ModelProvider, BaseLLMProvider] = {
    ModelProvider.GEMINI: GeminiLLMProvider(),
}


def create_chat_model(
    spec: ModelSpec,
    credentials: LLMCredentials,
) -> BaseChatModel:
    r"""Chat model factory for the application.

    Args:
        spec: Model specification.
        credentials: LLM credentials.

    Returns:
        BaseChatModel: Chat model.
    """
    try:
        provider = _PROVIDERS[spec.provider]
    except KeyError as e:
        logging.error(f'create_chat_model: Unsupported LLM provider: {spec.provider}')
        raise LLMUnsupportedProviderException(
            f'Internal server error. Please try again later.'
        ) from e
    return provider.build_model(spec, credentials)
