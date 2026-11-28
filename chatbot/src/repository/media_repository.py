from abc import ABC, abstractmethod

from chatbot.src.dto.request.media import Media
from chatbot.src.model.media_model import MediaModel


class MediaRepositoryBase(ABC):
    @abstractmethod
    def save_media(
        self, media: list[Media], prompt_request_id: str
    ) -> list[MediaModel]:
        """Save media to the database.

        Args:
            media: The media to save.
            prompt_request_id: The prompt request id.

        Returns:
            The media models.
        """

    @abstractmethod
    def get_media(self, prompt_request_id: str) -> list[MediaModel]:
        """Get all media for a request.

        Args:
            prompt_request_id: The prompt request id.

        Returns:
            The list of media models.
        """
