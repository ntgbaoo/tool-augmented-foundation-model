from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.model.factory import llm
from chatbot.src.service.llm.model.model_spec import LLMModelProvider, LLMModelSpec
from chatbot.src.service.llm.model.providers.base import BaseLLMProvider


@llm
class GeminiLLMProvider(BaseLLMProvider):
    r"""Gemini LLM provider for the application."""

    @property
    def provider(self) -> LLMModelProvider:
        return LLMModelProvider.GEMINI

    def build_model(
        self,
        model_spec: LLMModelSpec,
        credentials: LLMCredentials,
    ) -> BaseChatModel:
        r"""Create a ``ChatGoogleGenerativeAI`` instance from ``model_spec``.

        Args:
            model_spec (LLMModelSpec): Model name and generation parameters.
            credentials (LLMCredentials): Provider API keys.

        Returns:
            BaseChatModel: LangChain chat model for the agent.
        """
        return ChatGoogleGenerativeAI(
            model=model_spec.model_name,
            google_api_key=credentials.get_api_key(model_spec.provider),
            temperature=model_spec.temperature,
            max_output_tokens=model_spec.max_tokens,
        )
