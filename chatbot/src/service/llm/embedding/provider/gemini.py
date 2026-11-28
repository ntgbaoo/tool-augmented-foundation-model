from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import SecretStr

from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.embedding.factory import embedding_model
from chatbot.src.service.llm.embedding.model_spec import (
    EmbeddingModelProvider,
    EmbeddingModelSpec,
)
from chatbot.src.service.llm.embedding.provider.base import BaseEmbeddingModelProvider
from chatbot.src.service.llm.model.model_spec import LLMModelProvider


@embedding_model
class GeminiEmbeddingModelProvider(BaseEmbeddingModelProvider):
    r"""Gemini embedding provider using ``GoogleGenerativeAIEmbeddings``."""

    @property
    def provider(self) -> EmbeddingModelProvider:
        return EmbeddingModelProvider.GEMINI

    def build_embedding_model(
        self,
        spec: EmbeddingModelSpec,
        credentials: LLMCredentials,
    ) -> Embeddings:
        r"""Create a Gemini embeddings client for ``spec.model``.

        Args:
            spec (EmbeddingModelSpec): Provider and model id.
            credentials (LLMCredentials): API keys (Gemini vault entry).

        Returns:
            Embeddings: LangChain client for ``embed_query`` / ``embed_documents``.
        """
        return GoogleGenerativeAIEmbeddings(
            model=spec.model.value,
            api_key=SecretStr(credentials.get_api_key(LLMModelProvider.GEMINI)),
        )
