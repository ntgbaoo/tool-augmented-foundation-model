from abc import ABC, abstractmethod
from typing import List, Tuple

from server.src.dto.request.prompt_request import PromptRequest
from server.src.dto.response.prompt_streaming_response import (
    PromptStreamingEventResponse,
)
from server.src.model.media_model import MediaModel
from server.src.model.prompt_model import (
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
        """Initialize a prompt request and return the request id.

        Args:
            prompt_request: The prompt request to initialize.

        Returns:
            The prompt request uuid.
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
