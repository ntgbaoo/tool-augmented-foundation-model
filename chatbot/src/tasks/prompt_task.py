import logging

from chatbot.src.celery_app import celery
from chatbot.src.dto.response.prompt_response import PromptResponse
from chatbot.src.dto.response.prompt_streaming_response import (
    FailedEvent,
    PromptStreamEventType,
)
from chatbot.src.global_config import GlobalConfig
from chatbot.src.model.prompt_model import PromptRequestStatus
from chatbot.src.service.llm.config.register import get_agent_runtime_config
from chatbot.src.service.llm.StreamingUpdatePublisher import (
    RedisStreamingUpdatePublisher,
)
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)
from chatbot.src.service.service_container import ServiceContainer

REDIS_PROMPT_TASK_PUBSUB_PREFIX = 'prompt'


@celery.task(name='chatbot.src.tasks.prompt_task.process_prompt_request')
def process_prompt_request(prompt_request_id: str) -> dict[str, str]:
    """Runs the multimodal agent for a prompt request and persists the result.

    Publishes progress events (tool rationale, text deltas, completion or failure)
    via Redis while the agent streams. Updates request status to ``completed`` or
    ``failed``.

    Args:
        prompt_request_id (str): Id returned from ``POST /prompt/submit``.

    Returns:
        dict[str, str]: JSON-serializable ``PromptResponse`` with ``prompt_request_id``
        and ``conversation_id``.

    Raises:
        Exception: Re-raised after status is set to ``failed`` and a ``failed`` event
            is published.
    """
    global_config = GlobalConfig()
    service_container = ServiceContainer.get()
    prompt_repository = service_container.prompt_repository
    media_repository = service_container.media_repository

    prompt_request_model = prompt_repository.get_prompt_request(prompt_request_id)
    conversation = prompt_repository.get_conversation(
        fingerprint_id=prompt_request_model.fingerprint_id,
        conversation_id=prompt_request_model.conversation_id,
    )
    media_request_models = media_repository.get_media(prompt_request_id)

    logging.info(
        f'process_prompt_request: Retrieved {len(media_request_models)} media files for request {prompt_request_model.prompt_request_id}'
    )

    runtime_media_repository = RuntimeMediaRepository.from_media_models(
        media_request_models
    )

    logging.info(
        'process_prompt_request: processing %s',
        prompt_request_model.prompt_request_id,
    )

    agent_runtime_config = get_agent_runtime_config(
        global_config.orchestrator_agent_runtime_config
    )

    tools = service_container.tool_registry.get_tools()

    streaming_event_update_publisher = RedisStreamingUpdatePublisher(
        topic=REDIS_PROMPT_TASK_PUBSUB_PREFIX,
        id=prompt_request_model.prompt_request_id,
        redis_client=service_container.redis_client,
        prompt_repository=service_container.prompt_repository,
    )

    try:
        response = service_container.llm_service.generate_agent_response(
            prompt=prompt_request_model.prompt,
            spec=agent_runtime_config.model_spec,
            tools=tools,
            runtime_media_repository=runtime_media_repository,
            prompt_request_id=prompt_request_id,
            conversation=conversation,
            fingerprint_id=prompt_request_model.fingerprint_id,
            streaming_event_update_publisher=streaming_event_update_publisher,
        )
    except Exception as exc:
        logging.exception(
            'process_prompt_request: failed for %s',
            prompt_request_id,
        )
        prompt_repository.update_prompt_request_status(
            prompt_request_model.prompt_request_id,
            PromptRequestStatus.FAILED,
        )
        failure_message = str(exc).strip() or exc.__class__.__name__
        streaming_event_update_publisher.publish(
            FailedEvent(
                event_type=PromptStreamEventType.FAILED,
                message=failure_message,
            )
        )
        raise

    prompt_response_model = prompt_repository.save_prompt_response(
        response=response,
        prompt_request_id=prompt_request_model.prompt_request_id,
    )

    prompt_repository.update_prompt_request_status(
        prompt_request_model.prompt_request_id,
        PromptRequestStatus.COMPLETED,
    )

    return PromptResponse(
        prompt_request_id=prompt_response_model.prompt_request_id,
        conversation_id=prompt_request_model.conversation_id,
    ).model_dump(mode='json')
