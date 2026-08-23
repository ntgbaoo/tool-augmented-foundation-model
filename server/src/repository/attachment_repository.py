from abc import ABC, abstractmethod

from server.src.dto.request.attachment import Attachment
from server.src.model.attachment_model import AttachmentModel


class AttachmentRepositoryBase(ABC):
    @abstractmethod
    def save_attachments(
        self, attachments: list[Attachment], prompt_request_id: str
    ) -> list[AttachmentModel]:
        """Save an attachment to the database.

        Args:
            attachments: The attachments to save.
            prompt_request_id: The prompt request id.

        Returns:
            The attachment model.
        """

    @abstractmethod
    def get_attachments(self, prompt_request_id: str) -> list[AttachmentModel]:
        """Get all attachments for a request.

        Args:
            prompt_request_id: The prompt request id.

        Returns:
            The list of attachment models.
        """
