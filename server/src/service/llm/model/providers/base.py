from abc import ABC, abstractmethod

from langchain_core.language_models.chat_models import BaseChatModel
from server.src.service.llm.credentials import LLMCredentials
from server.src.service.llm.model.model_hyperparameters import ModelSpec


class BaseLLMProvider(ABC):
    r"""Base LLM provider for the application."""

    @abstractmethod
    def build_model(
        self,
        model_spec: ModelSpec,
        credentials: LLMCredentials,
    ) -> BaseChatModel: ...
