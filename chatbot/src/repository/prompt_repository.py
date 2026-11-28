from abc import ABC, abstractmethod
from typing import List, Tuple

from chatbot.src.dto.request.prompt_request import PromptRequest
from chatbot.src.dto.response.prompt_streaming_response import (
    PromptStreamingEventResponse,
)
from chatbot.src.model.media_model import MediaModel
from chatbot.src.model.prompt_model import (
    ConversationModel,
    PromptEventModel,
    PromptRequestModel,
    PromptRequestStatus,
    PromptResponseModel,
)


class PromptRepositoryBase(ABC):
    @abstractmethod
    def initialize_prompt_request(
        self, prompt_request: PromptRequest
    ) -> Tuple[PromptRequestModel, List[MediaModel]]:
        """Persist a prompt request and its media.

        When ``conversation_id`` is omitted, a new conversation is created.
        When it is set, the conversation must belong to ``fingerprint_id``.

        Args:
            prompt_request (PromptRequest): Submit payload including fingerprint
                and optional conversation id.

        Returns:
            Tuple[PromptRequestModel, List[MediaModel]]: Persisted request and media.
        """

    @abstractmethod
    def get_prompt_request(self, prompt_request_id: str) -> PromptRequestModel:
        """Get a prompt request by id.

        Args:
            prompt_request_id: The id of the prompt request to get.

        Returns:
            The prompt request model.
        """

    @abstractmethod
    def save_prompt_response(
        self, response: str, prompt_request_id: str
    ) -> PromptResponseModel:
        """Save a prompt response and return the response id.

        Args:
            response: The response to save.
            prompt_request_id: The id of the prompt request to save the response for.

        Returns:
            The prompt response model.
        """

    @abstractmethod
    def update_prompt_request_status(
        self, prompt_request_id: str, status: PromptRequestStatus
    ) -> None:
        """Update the status of a prompt request.

        Args:
            prompt_request_id: The id of the prompt request to update the status for.
            status: The new status to set.
        """

    @abstractmethod
    def add_prompt_event(
        self,
        prompt_request_id: str,
        event: PromptStreamingEventResponse,
    ) -> PromptEventModel:
        """Append a streaming event and assign the next ``seq`` for the request.

        Args:
            prompt_request_id (str): Target prompt request.
            event (PromptStreamingEventResponse): Event payload to persist.

        Returns:
            PromptEventModel: Stored row including assigned ``seq`` and ``created_at``.
        """

    @abstractmethod
    def get_all_prompt_events(
        self,
        prompt_request_id: str,
    ) -> List[PromptEventModel]:
        """Return all stream events for a request in ascending ``seq`` order.

        Args:
            prompt_request_id (str): Target prompt request.

        Returns:
            List[PromptEventModel]: All stream events for the request in ascending ``seq`` order.
        """

    @abstractmethod
    def get_conversation(
        self, fingerprint_id: str, conversation_id: str
    ) -> ConversationModel:
        """Load completed request-response pairs for a conversation.

        Args:
            fingerprint_id (str): Client fingerprint that owns the conversation.
            conversation_id (str): Conversation to load.

        Returns:
            ConversationModel: Completed pairs in chronological order. Empty when
            the conversation has no completed turns yet.
        """
