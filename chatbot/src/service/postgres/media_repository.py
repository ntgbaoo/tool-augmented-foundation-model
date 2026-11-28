from chatbot.src.dto.request.media import Media
from chatbot.src.exception.postgres_exception import PostgresException
from chatbot.src.model.media_model import MediaModel
from chatbot.src.repository.media_repository import MediaRepositoryBase
from chatbot.src.service.postgres.postgres_client import PostgresClient


class MediaRepositoryPostgres(MediaRepositoryBase):
    def __init__(self, postgres_client: PostgresClient):
        self._postgres_client = postgres_client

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
        sql = """
            INSERT INTO request_media (prompt_request_id, content_type, data, kind)
            VALUES (:prompt_request_id, :content_type, :data, :kind)
            RETURNING request_media_id, prompt_request_id, content_type, data, kind, created_at
        """
        params_list = [
            {
                'prompt_request_id': prompt_request_id,
                'content_type': item.content_type,
                'data': item.data,
                'kind': item.kind.value,
            }
            for item in media
        ]
        rows = self._postgres_client.executemany_and_fetch_all(sql, params_list)
        if rows is None:
            raise PostgresException(
                f'MediaRepositoryPostgres: Failed to save media '
                f'for request {prompt_request_id}',
            )
        return [MediaModel.model_validate(row) for row in rows]

    def get_media(self, prompt_request_id: str) -> list[MediaModel]:
        """Get all media for a request.

        Args:
            prompt_request_id: The prompt request id.

        Returns:
            The list of media models.
        """
        sql = """
            SELECT request_media_id, prompt_request_id, content_type, data, kind, created_at
            FROM request_media
            WHERE prompt_request_id = :prompt_request_id
        """
        params = {
            'prompt_request_id': prompt_request_id,
        }
        rows = self._postgres_client.execute_and_fetch_all(sql, params)
        if rows is None:
            raise PostgresException(
                f'MediaRepositoryPostgres: Failed to get media '
                f'for request {prompt_request_id}',
            )
        return [MediaModel.model_validate(row) for row in rows]
