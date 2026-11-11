import logging
from typing import Any, List, Optional, Sequence, cast

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.tools import BaseTool
from server.src.dto.response.prompt_streaming_response import (
    CompleteResponseEvent,
    FailedEvent,
    PromptStreamEventType,
    PromptStreamingEventResponse,
    ResponseDeltaEvent,
    ToolCallEvent,
)
from server.src.exception.base import AppError
from server.src.exception.llm_exception import LLMProviderException
from server.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from server.src.service.llm.chain.base import ChainFactory, ChainType
from server.src.service.llm.credentials import LLMCredentials
from server.src.service.llm.model.factory import create_chat_model
from server.src.service.llm.model.model_spec import LLMModelSpec
from server.src.service.llm.prompt_templates.system_prompt import multimodal_prompt
from server.src.service.llm.StreamingUpdatePublisher import StreamingUpdatePublisher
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

    def _get_model(self, spec: LLMModelSpec) -> BaseChatModel:
        return create_chat_model(spec, self._credentials)

    def generate_response(
        self, prompt: str, spec: LLMModelSpec, chain_type: ChainType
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
        spec: LLMModelSpec,
        tools: Sequence[BaseTool],
        runtime_media_repository: RuntimeMediaRepository,
        prompt_request_id: str,
        streaming_event_update_publisher: Optional[StreamingUpdatePublisher] = None,
    ) -> str:
        r"""Generate a response using a tool-augmented agent.

        Creates a per-request ``RuntimeGraphRepository``, seeds initial agent state
        with existing media and graph ids, and injects both repositories via
        ``ToolRuntimeContext`` for tool access and dynamic prompt sections.

        Args:
            prompt (str): User message to send as the initial human turn.
            spec (LLMModelSpec): Model provider, name, and generation parameters.
            tools (Sequence[BaseTool]): Registered tools exposed to the agent.
            runtime_media_repository (RuntimeMediaRepository): Media loaded for this request.
            prompt_request_id (str): Correlation id for logging and S3 publish paths.
            streaming_event_update_publisher (Optional[StreamingUpdatePublisher]): When set,
                publishes tool-call, delta, and terminal events during the agent stream.

        Returns:
            str: Text content of the agent's final assistant message.

        Raises:
            ValueError: If ``streaming_event_update_publisher`` is not a
                ``StreamingUpdatePublisher`` implementation.
            AppError: Re-raised from downstream application errors.
            LLMProviderException: If the agent or model invocation fails unexpectedly.
        """
        logging.info(
            'LLMService: Generating agent response for prompt: %s with %d tools',
            prompt,
            len(tools),
        )
        if streaming_event_update_publisher is not None and not isinstance(
            streaming_event_update_publisher, StreamingUpdatePublisher
        ):
            raise ValueError(
                'streaming_event_update_publisher must be an instance of StreamingUpdatePublisher'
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
            'media_ids': runtime_media_repository.ids(),
            'graph_ids': runtime_graph_repository.ids(),
            'published_media_urls': [],
            'messages': [HumanMessage(content=prompt)],
        }
        context = ToolRuntimeContext(
            media_repository=runtime_media_repository,
            graph_repository=runtime_graph_repository,
            prompt_request_id=prompt_request_id,
        )
        parts: list[str] = []
        try:
            logging.info('LLMService: Streaming agent for prompt: %s', prompt)
            for mode, chunk in agent.stream(
                cast(Any, initial_state),
                context=context,
                stream_mode=['messages', 'updates'],
            ):
                if mode == 'messages':
                    text = self._parse_message_stream(
                        cast(tuple[BaseMessage, Any], chunk),
                    )
                    if text:
                        parts.append(text)
                        self._maybe_publish_event(
                            ResponseDeltaEvent(
                                event_type=PromptStreamEventType.RESPONSE_DELTA,
                                response_delta=text,
                            ),
                            streaming_event_update_publisher,
                        )
                    continue

                if mode == 'updates':
                    tool_call_events = self._parse_update_stream(
                        cast(dict[str, Any], chunk),
                    )
                    for tool_call_event in tool_call_events:
                        self._maybe_publish_event(
                            tool_call_event,
                            streaming_event_update_publisher,
                        )

            final_text = ''.join(parts)
            if final_text.strip():
                self._maybe_publish_event(
                    CompleteResponseEvent(
                        event_type=PromptStreamEventType.COMPLETE_RESPONSE,
                        complete_response=final_text,
                    ),
                    streaming_event_update_publisher,
                )
            else:
                self._maybe_publish_event(
                    FailedEvent(
                        event_type=PromptStreamEventType.FAILED,
                        message='Agent finished without assistant text',
                    ),
                    streaming_event_update_publisher,
                )
            return final_text
        except AppError:
            raise
        except Exception as exc:
            raise LLMProviderException(
                f'LLMService: Exception occurred for agent prompt: {prompt}: {exc}',
            ) from exc

    def _parse_message_stream(self, chunk: tuple[BaseMessage, Any]) -> Optional[str]:
        """Extract user-visible assistant text from one ``messages`` stream chunk.

        Ignores tool-call token chunks, tool/human messages, and empty assistant
        content so transcription and other tool output are not streamed as deltas.

        Args:
            chunk (tuple[BaseMessage, Any]): LangGraph ``(message, metadata)`` pair.

        Returns:
            Optional[str]: Assistant text for this chunk, or ``None`` if it should
            not be published.
        """
        message, _metadata = chunk
        if getattr(message, 'tool_call_chunks', None):
            return None
        # Token stream uses AIMessageChunk (type "AIMessageChunk"), not "ai".
        if not isinstance(message, (AIMessage, AIMessageChunk)):
            return None

        text = str(message.text)
        return text if text else None

    def _parse_update_stream(self, chunk: dict[str, Any]) -> List[ToolCallEvent]:
        """Build tool-call stream events from one ``updates`` stream chunk.

        Reads each tool call's ``reason`` argument (user-facing progress text) and
        skips entries with blank reasons.

        Args:
            chunk (dict[str, Any]): Node update map from LangGraph ``updates`` mode.

        Returns:
            List[ToolCallEvent]: Zero or more events to publish for this chunk.
        """
        tool_call_events = []
        for update in chunk.values():
            for message in update.get('messages') or []:
                for tool_call in getattr(message, 'tool_calls', None) or []:
                    args = dict(tool_call.get('args') or {})
                    reason = args.pop('reason', '')
                    if not isinstance(reason, str):
                        reason = str(reason)
                    if reason.strip():
                        tool_call_events.append(
                            ToolCallEvent(
                                event_type=PromptStreamEventType.TOOL_CALL,
                                reasoning=reason,
                            )
                        )
        return tool_call_events

    def _maybe_publish_event(
        self,
        event: PromptStreamingEventResponse,
        streaming_event_update_publisher: Optional[StreamingUpdatePublisher],
    ) -> None:
        """Publishes ``event`` when a streaming publisher is configured.

        Args:
            event (PromptStreamingEventResponse): Delta, tool-call, or terminal payload.
            streaming_event_update_publisher (Optional[StreamingUpdatePublisher]): Target
                publisher, or ``None`` to no-op (non-streaming agent runs).
        """
        if streaming_event_update_publisher is not None:
            streaming_event_update_publisher.publish(event)
