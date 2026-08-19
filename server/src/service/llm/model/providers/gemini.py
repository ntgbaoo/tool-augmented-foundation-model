from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from server.src.service.llm.credentials import LLMCredentials
from server.src.service.llm.model.model_hyperparameters import ModelSpec
from server.src.service.llm.model.providers.base import BaseLLMProvider


class GeminiLLMProvider(BaseLLMProvider):
    r"""Gemini LLM provider for the application."""

    def build_model(
        self,
        model_spec: ModelSpec,
        credentials: LLMCredentials,
    ) -> BaseChatModel:
        return ChatGoogleGenerativeAI(
            model=model_spec.model_name,
            google_api_key=credentials.get_api_key(model_spec.provider),
            temperature=model_spec.temperature,
            max_output_tokens=model_spec.max_tokens,
        )
