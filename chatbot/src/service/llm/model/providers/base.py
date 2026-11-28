from abc import ABC, abstractmethod

from langchain_core.language_models.chat_models import BaseChatModel

from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.model.model_spec import LLMModelProvider, LLMModelSpec


class BaseLLMProvider(ABC):
    r"""Base LLM provider for the application."""

    @property
    @abstractmethod
    def provider(self) -> LLMModelProvider: ...

    @abstractmethod
    def build_model(
        self,
        model_spec: LLMModelSpec,
        credentials: LLMCredentials,
    ) -> BaseChatModel:
        r"""Construct a LangChain chat model for ``model_spec``.

        Args:
            model_spec (LLMModelSpec): Provider, model name, and generation parameters.
            credentials (LLMCredentials): Provider API keys.

        Returns:
            BaseChatModel: Chat model for agent and chain calls.
        """
        ...
