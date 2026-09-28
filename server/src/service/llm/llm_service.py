import logging
from typing import Any, Sequence, cast

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool
from server.src.exception.base import AppError
from server.src.exception.llm_exception import LLMProviderException
from server.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from server.src.service.llm.chain.base import ChainFactory, ChainType
from server.src.service.llm.credentials import LLMCredentials
from server.src.service.llm.model.factory import create_chat_model
from server.src.service.llm.model.model_hyperparameters import ModelSpec
from server.src.service.llm.prompt_templates.system_prompt import multimodal_prompt
from server.src.service.llm.tool.runtime import MultimodalAgentState, ToolRuntimeContext
from server.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)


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
        except AppError:
            raise
        except Exception as exc:
            raise LLMProviderException(
                f'LLMService: Exception occurred for prompt: {prompt}: {exc}',
            ) from exc

    def generate_agent_response(
        self,
        prompt: str,
        spec: ModelSpec,
        tools: Sequence[BaseTool],
        runtime_media_repository: RuntimeMediaRepository,
        prompt_request_id: str,
    ) -> str:
        r"""Generate a response using a tool-augmented agent.

        Creates a per-request ``RuntimeGraphRepository``, seeds initial agent state
        with existing media and graph ids, and injects both repositories via
        ``ToolRuntimeContext`` for tool access and dynamic prompt sections.

        Args:
            prompt (str): User message to send as the initial human turn.
            spec (ModelSpec): Model provider, name, and generation parameters.
            tools (Sequence[BaseTool]): Registered tools exposed to the agent.
            runtime_media_repository (RuntimeMediaRepository): Media loaded for this request.
            prompt_request_id (str): Correlation id for logging and S3 publish paths.

        Returns:
            str: Text content of the agent's final assistant message.

        Raises:
            AppError: Re-raised from downstream application errors.
            LLMProviderException: If the agent or model invocation fails unexpectedly.
        """
        logging.info(
            'LLMService: Generating agent response for prompt: %s with %d tools',
            prompt,
            len(tools),
        )
        model = self._get_model(spec)
        agent = create_agent(
            model,
            tools=list(tools),
            state_schema=MultimodalAgentState,
            context_schema=ToolRuntimeContext,
            middleware=[multimodal_prompt],
        )
        runtime_graph_repository = RuntimeGraphRepository()

        initial_state: MultimodalAgentState = {
            'media_ids': runtime_media_repository.get_media_ids(),
            'graph_ids': runtime_graph_repository.get_graph_ids(),
            'published_media_urls': [],
            'messages': [HumanMessage(content=prompt)],
        }
        try:
            logging.info('LLMService: Invoking agent for prompt: %s', prompt)
            result = agent.invoke(
                cast(Any, initial_state),
                context=ToolRuntimeContext(
                    media_repository=runtime_media_repository,
                    graph_repository=runtime_graph_repository,
                    prompt_request_id=prompt_request_id,
                ),
            )
            return result['messages'][-1].text

        except AppError:
            raise
        except Exception as exc:
            raise LLMProviderException(
                f'LLMService: Exception occurred for agent prompt: {prompt}: {exc}',
            ) from exc
