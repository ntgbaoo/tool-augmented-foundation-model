from abc import ABC, abstractmethod

from langchain_core.embeddings import Embeddings

from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.embedding.model_spec import (
    EmbeddingModelProvider,
    EmbeddingModelSpec,
)


class BaseEmbeddingModelProvider(ABC):
    r"""Builds vendor-specific LangChain ``Embeddings`` clients from a spec."""

    @property
    @abstractmethod
    def provider(self) -> EmbeddingModelProvider: ...

    @abstractmethod
    def build_embedding_model(
        self,
        spec: EmbeddingModelSpec,
        credentials: LLMCredentials,
    ) -> Embeddings:
        r"""Construct a LangChain ``Embeddings`` client for ``spec``.

        Args:
            spec (EmbeddingModelSpec): Provider and model id.
            credentials (LLMCredentials): Provider API keys.

        Returns:
            Embeddings: Client implementing ``embed_query`` / ``embed_documents``.
        """
        ...
