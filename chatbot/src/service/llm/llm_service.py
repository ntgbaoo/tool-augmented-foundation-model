import logging
from typing import Any, List, Literal, Optional, Sequence, cast

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain.agents.middleware.internal_call_transformer import (
    INTERNAL_CALL_METADATA_KEY,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    BaseMessage,
    HumanMessage,
)
from langchain_core.tools import BaseTool
from langgraph.store.base import BaseStore
from langmem import create_manage_memory_tool, create_search_memory_tool

from chatbot.src.dto.response.prompt_streaming_response import (
    CompleteResponseEvent,
    FailedEvent,
    PromptStreamEventType,
    PromptStreamingEventResponse,
    ResponseDeltaEvent,
    ToolCallEvent,
)
from chatbot.src.exception.base import AppError
from chatbot.src.exception.llm_exception import LLMProviderException
from chatbot.src.model.prompt_model import ConversationModel
from chatbot.src.service.graph.graph_runtime_repository import RuntimeGraphRepository
from chatbot.src.service.llm.chain.base import ChainFactory, ChainType
from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.model.factory import create_chat_model
from chatbot.src.service.llm.model.model_spec import LLMModelSpec
from chatbot.src.service.llm.prompt_templates.system_prompt import multimodal_prompt
from chatbot.src.service.llm.StreamingUpdatePublisher import StreamingUpdatePublisher
from chatbot.src.service.llm.tool.runtime import (
    MultimodalAgentState,
    ToolRuntimeContext,
)
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)

DEFAULT_SUMMARIZATION_TRIGGER: tuple[Literal['tokens'], int] = ('tokens', 4000)
DEFAULT_SUMMARIZATION_KEEP: tuple[Literal['messages'], int] = ('messages', 10)
MEMORY_NAMESPACE = ('memories', '{fingerprint_id}')
_SUMMARIZATION_SOURCE = 'summarization'


def _is_internal_model_stream(metadata: Any) -> bool:
    """Return whether a messages chunk is a middleware-internal model call.

    Summarization tags its summary model call with ``lc_source`` and
    ``lc_internal_call``. Legacy ``stream_mode='messages'`` still emits those
    tokens. ``InternalCallTransformer`` only hides them from ``run.messages``.

    Args:
        metadata (Any): LangGraph metadata paired with the streamed message.

    Returns:
        bool: True when the chunk must not be published as assistant text.
    """
    if not isinstance(metadata, dict):
        return False
    if metadata.get('lc_source') == _SUMMARIZATION_SOURCE:
        return True
    return INTERNAL_CALL_METADATA_KEY in metadata


class LLMService:
    r"""Generate LLM responses, including tool-augmented agent runs.

    Agent runs reuse completed conversation turns, compress long histories with
    ``SummarizationMiddleware``, and persist user memories in ``memory_store``
    namespaced by fingerprint.

    Args:
        credentials (LLMCredentials): Provider API keys used to build chat models.
        chain_factory (ChainFactory): Factory for non-agent chain types.
        memory_store (BaseStore): LangGraph store for cross-conversation user memories.
    """

    def __init__(
        self,
        credentials: LLMCredentials,
        chain_factory: ChainFactory,
        memory_store: BaseStore,
    ):
        self._credentials = credentials
        self._chain_factory = chain_factory
        self._memory_store = memory_store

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
        conversation: ConversationModel,
        fingerprint_id: str,
        streaming_event_update_publisher: Optional[StreamingUpdatePublisher] = None,
    ) -> str:
        r"""Generate a response using a tool-augmented agent.

        Creates a per-request ``RuntimeGraphRepository``, seeds initial agent state
        with existing media, graph ids, and conversation history, and injects both
        repositories via ``ToolRuntimeContext``. Attaches LangGraph memory tools
        namespaced by ``fingerprint_id``.

        Args:
            prompt (str): User message to send as the current human turn.
            spec (LLMModelSpec): Model provider, name, and generation parameters.
            tools (Sequence[BaseTool]): Registered tools exposed to the agent.
            runtime_media_repository (RuntimeMediaRepository): Media loaded for this request.
            prompt_request_id (str): Correlation id for logging and S3 publish paths.
            conversation (ConversationModel): Completed request-response pairs for this chat.
            fingerprint_id (str): Client fingerprint used as the long-term memory namespace.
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
            tools=self._agent_tools(tools),
            store=self._memory_store,
            state_schema=MultimodalAgentState,
            context_schema=ToolRuntimeContext,
            middleware=[
                SummarizationMiddleware(
                    model=model,
                    trigger=DEFAULT_SUMMARIZATION_TRIGGER,
                    keep=DEFAULT_SUMMARIZATION_KEEP,
                ),
                multimodal_prompt,
            ],
        )
        runtime_graph_repository = RuntimeGraphRepository()

        messages = self._prepare_conversation_context(prompt, conversation)

        initial_state: MultimodalAgentState = {
            'media_ids': runtime_media_repository.ids(),
            'graph_ids': runtime_graph_repository.ids(),
            'published_media_urls': [],
            'messages': cast(list[AnyMessage], messages),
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
                config={'configurable': {'fingerprint_id': fingerprint_id}},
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

        Ignores tool-call token chunks, tool/human messages, empty assistant
        content, and middleware-internal model calls such as conversation
        summarization. Those calls are not the user-facing answer.

        Args:
            chunk (tuple[BaseMessage, Any]): LangGraph ``(message, metadata)`` pair.

        Returns:
            Optional[str]: Assistant text for this chunk, or ``None`` if it should
            not be published.
        """
        message, metadata = chunk
        if _is_internal_model_stream(metadata):
            return None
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
        skips entries with blank reasons. Ignores non-dict chunks and node
        updates (LangGraph can emit ``None`` for nodes such as summarization).

        Args:
            chunk (dict[str, Any]): Node update map from LangGraph ``updates`` mode.

        Returns:
            List[ToolCallEvent]: Zero or more events to publish for this chunk.
        """
        if not isinstance(chunk, dict):
            return []

        tool_call_events = []
        for update in chunk.values():
            if not isinstance(update, dict):
                continue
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

    def _agent_tools(self, tools: Sequence[BaseTool]) -> List[BaseTool]:
        """Append LangGraph store memory tools namespaced by fingerprint.

        Args:
            tools (Sequence[BaseTool]): Expert tools from the tool registry.

        Returns:
            List[BaseTool]: Expert tools plus ``manage_memory`` and ``search_memory``.
        """
        return [
            *tools,
            create_manage_memory_tool(namespace=MEMORY_NAMESPACE),
            create_search_memory_tool(namespace=MEMORY_NAMESPACE),
        ]

    def _prepare_conversation_context(
        self, prompt: str, conversation: ConversationModel
    ) -> list[HumanMessage | AIMessage]:
        """Build agent messages from completed conversation pairs plus the current prompt.

        ``SummarizationMiddleware`` compresses this list when it exceeds the token trigger.

        Args:
            prompt (str): Current user turn.
            conversation (ConversationModel): Completed request-response pairs.

        Returns:
            list[HumanMessage | AIMessage]: Alternating human/AI history followed by
            the new human message.
        """
        messages: list[HumanMessage | AIMessage] = []
        for pair in conversation.conversation:
            messages.append(HumanMessage(content=pair.request.prompt))
            messages.append(AIMessage(content=pair.response.response))
        messages.append(HumanMessage(content=prompt))
        return messages
