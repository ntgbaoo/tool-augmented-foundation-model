import logging

from server.src.dto.request.attachment import Attachment
from server.src.exception.postgres_exception import PostgresException
from server.src.model.attachment_model import AttachmentModel
from server.src.repository.attachment_repository import AttachmentRepositoryBase
from server.src.service.postgres.postgres_client import PostgresClient


class AttachmentRepositoryPostgres(AttachmentRepositoryBase):
    def __init__(self, postgres_client: PostgresClient):
        self._postgres_client = postgres_client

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
        sql = """
            INSERT INTO request_attachments (prompt_request_id, content_type, data, kind)
            VALUES (:prompt_request_id, :content_type, :data, :kind)
            RETURNING request_attachment_id, prompt_request_id, content_type, data, kind, created_at
        """
        params_list = [
            {
                'prompt_request_id': prompt_request_id,
                'content_type': attachment.content_type,
                'data': attachment.data,
                'kind': attachment.kind.value,
            }
            for attachment in attachments
        ]
        rows = self._postgres_client.executemany_and_fetch_all(sql, params_list)
        if rows is None:
            logging.error(
                'AttachmentRepositoryPostgres: Failed to save attachments for request %s',
                prompt_request_id,
            )
            raise PostgresException(message='Failed to save attachments')
        return [AttachmentModel.model_validate(row) for row in rows]

    def get_attachments(self, prompt_request_id: str) -> list[AttachmentModel]:
        """Get all attachments for a request.

        Args:
            prompt_request_id: The prompt request id.

        Returns:
            The list of attachment models.
        """
        sql = """
            SELECT request_attachment_id, prompt_request_id, content_type, data, kind, created_at
            FROM request_attachments
            WHERE prompt_request_id = :prompt_request_id
        """
        params = {
            'prompt_request_id': prompt_request_id,
        }
        rows = self._postgres_client.execute_and_fetch_all(sql, params)
        if rows is None:
            logging.error(
                'AttachmentRepositoryPostgres: Failed to get attachments for request %s',
                prompt_request_id,
            )
            raise PostgresException(message='Failed to get attachments')
        return [AttachmentModel.model_validate(row) for row in rows]
