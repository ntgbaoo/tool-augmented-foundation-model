from abc import ABC, abstractmethod
from typing import List, Tuple

from server.src.dto.request.prompt_request import PromptRequest
from server.src.model.attachment_model import AttachmentModel
from server.src.model.prompt_model import (
    PromptRequestModel,
    PromptRequestStatus,
    PromptResponseModel,
)


class PromptRepositoryBase(ABC):
    @abstractmethod
    def initialize_prompt_request(
        self, prompt_request: PromptRequest
    ) -> Tuple[PromptRequestModel, List[AttachmentModel]]:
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
