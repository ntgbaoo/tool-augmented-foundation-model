from typing import Dict, List

from pydantic import BaseModel, Field
from server.src.dto.request.media import (
    AudioMedia,
    CsvMedia,
    ImageMedia,
    Media,
    MediaKind,
)
from server.src.model.media_model import MediaModel


def _media_from_model(media_model: MediaModel) -> Media:
    if media_model.kind == MediaKind.IMAGE:
        return ImageMedia(content_type=media_model.content_type, data=media_model.data)
    if media_model.kind == MediaKind.AUDIO:
        return AudioMedia(content_type=media_model.content_type, data=media_model.data)
    return CsvMedia(content_type=media_model.content_type, data=media_model.data)


class RuntimeMediaRepository(BaseModel):
    r"""Runtime media repository.

    Attributes:
        repository: A dictionary of media artifacts keyed by runtime media id.
    """

    repository: Dict[str, Media] = Field(default_factory=dict)

    def get_media_artifact(self, media_id: str) -> Media | None:
        r"""Get a media artifact from the repository.

        Args:
            media_id: The id of the media artifact to get.

        Returns:
            The media artifact, or None if not found.
        """
        return self.repository.get(media_id)

    def add_media_artifact(self, media: Media) -> str:
        r"""Add a media artifact to the repository.

        Args:
            media: The media artifact to add.

        Returns:
            The id of the added media artifact.
        """
        new_media_id = self._new_media_id(media.kind)
        self.repository[new_media_id] = media
        return new_media_id

    def get_media_ids(self) -> List[str]:
        r"""Get the list of media ids from the repository.

        Returns:
            The list of media ids.
        """
        return list(self.repository.keys())

    def get_media_ids_by_kind(self, kind: MediaKind) -> List[str]:
        r"""Get runtime media ids filtered by media kind.

        Args:
            kind (MediaKind): The media kind to filter by (e.g. ``MediaKind.AUDIO``).

        Returns:
            List[str]: Media ids whose artifacts match ``kind``.
        """
        ids_list = []
        for id, media in self.repository.items():
            if media.kind == kind:
                ids_list.append(id)
        return ids_list

    @classmethod
    def from_media_models(
        cls, media_models: List[MediaModel]
    ) -> 'RuntimeMediaRepository':
        r"""Create a runtime media repository from media models.

        Args:
            media_models: The media models to create the runtime media repository from.

        Returns:
            The runtime media repository.
        """
        repository = cls()
        for media_model in media_models:
            media = _media_from_model(media_model)
            media_id = repository._new_media_id(media_model.kind)
            repository.repository[media_id] = media
        return repository

    def _new_media_id(self, media_kind: MediaKind) -> str:
        return f'{media_kind.value}_{len(self.repository)}'
