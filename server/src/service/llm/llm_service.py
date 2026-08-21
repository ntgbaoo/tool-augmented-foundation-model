import logging

from langchain_core.language_models.chat_models import BaseChatModel
from server.src.exception.base import AppError
from server.src.exception.llm_exception import LLMProviderException
from server.src.service.llm.chain.base import ChainFactory, ChainType
from server.src.service.llm.credentials import LLMCredentials
from server.src.service.llm.model.factory import create_chat_model
from server.src.service.llm.model.model_hyperparameters import ModelSpec


class LLMService:
    r"""LLM service for the application.

    This class is responsible for generating responses from the LLM.

    The service uses the credentials to create a model and then generates a response from the model.

    The response is returned as a string.
    """

    def __init__(self, credentials: LLMCredentials, chain_factory: ChainFactory):
        self._credentials = credentials
        self._chain_factory = chain_factory

    def _get_model(self, spec: ModelSpec) -> BaseChatModel:
        return create_chat_model(spec, self._credentials)

    def generate_response(
        self, prompt: str, spec: ModelSpec, chain_type: ChainType
    ) -> str:
        r"""Generate a response from the LLM.

        Args:
            prompt: The prompt to generate a response from.
            spec: The model specification.
            chain_type: The type of chain to use.
        """
        logging.info(f'LLMService: Generating response from LLM for prompt: {prompt}')
        model = self._get_model(spec)
        chain = self._chain_factory.create(chain_type, model)
        try:
            logging.info(f'LLMService: Invoking chain for prompt: {prompt}')
            return chain.invoke({'input': prompt})
        except AppError as e:
            logging.error(f'LLMService: App error occurred for prompt: {prompt}: {e}')
            raise
        except Exception as exc:
            logging.error(f'LLMService: Exception occurred for prompt: {prompt}: {exc}')
            raise LLMProviderException(str(exc)) from exc
