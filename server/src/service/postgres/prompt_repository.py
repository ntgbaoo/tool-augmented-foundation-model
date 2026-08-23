import logging
from typing import List

from server.src.dto.request.prompt_request import PromptRequest
from server.src.exception.postgres_exception import PostgresException
from server.src.model.attachment_model import AttachmentModel
from server.src.model.prompt_model import (
    PromptRequestModel,
    PromptRequestStatus,
    PromptResponseModel,
)
from server.src.repository.prompt_repository import PromptRepositoryBase
from server.src.service.postgres.postgres_client import PostgresClient


class PromptRepositoryPostgres(PromptRepositoryBase):
    def __init__(self, postgres_client: PostgresClient):
        self._postgres_client = postgres_client

    def initialize_prompt_request(
        self, prompt_request: PromptRequest
    ) -> tuple[PromptRequestModel, List[AttachmentModel]]:
        prompt_sql = """
            INSERT INTO prompt_request (prompt)
            VALUES (:prompt)
            RETURNING
                prompt_request_id,
                prompt,
                status,
                error_message,
                created_at,
                updated_at
        """

        attachment_sql = """
            INSERT INTO request_attachments (prompt_request_id, content_type, data, kind)
            VALUES (:prompt_request_id, :content_type, :data, :kind)
            RETURNING request_attachment_id, prompt_request_id, content_type, data, kind, created_at
        """
        logging.info('PromptRepositoryPostgres: Initializing prompt request')

        with self._postgres_client.transaction() as conn:
            prompt_row = self._postgres_client.execute_and_fetch_one_on(
                conn, prompt_sql, {'prompt': prompt_request.prompt}
            )
            if prompt_row is None:
                logging.error(
                    'PromptRepositoryPostgres: Failed to initialize prompt request'
                )
                raise PostgresException(message='Internal server error')

            attachment_rows: List[dict] = []
            if prompt_request.attachments:
                params_list = [
                    {
                        'prompt_request_id': prompt_row['prompt_request_id'],
                        'content_type': a.content_type,
                        'data': a.data,
                        'kind': a.kind.value,
                    }
                    for a in prompt_request.attachments
                ]
                attachment_rows = self._postgres_client.executemany_and_fetch_all_on(
                    conn,
                    attachment_sql,
                    params_list,
                )

        return (
            PromptRequestModel.model_validate(prompt_row),
            [AttachmentModel.model_validate(r) for r in attachment_rows],
        )

    def get_prompt_request(self, prompt_request_id: str) -> PromptRequestModel:
        sql = """
            SELECT
                prompt_request_id,
                prompt,
                status,
                error_message,
                created_at,
                updated_at
            FROM prompt_request
            WHERE prompt_request_id = :prompt_request_id
        """
        row = self._postgres_client.execute_and_fetch_one(
            sql,
            {'prompt_request_id': prompt_request_id},
        )
        if row is None:
            raise RuntimeError('Failed to get prompt request')

        return PromptRequestModel.model_validate(row)

    def save_prompt_response(
        self, response: str, prompt_request_id: str
    ) -> PromptResponseModel:
        sql = """
            INSERT INTO prompt_response (prompt_request_id, response)
            VALUES (:prompt_request_id, :response)
            RETURNING prompt_request_id, response, prompt_response_id, created_at
        """

        params = {
            'prompt_request_id': prompt_request_id,
            'response': response,
        }
        row = self._postgres_client.execute_and_fetch_one(
            sql,
            params,
        )
        if row is None:
            raise RuntimeError('Failed to save prompt response')

        return PromptResponseModel.model_validate(row)

    def update_prompt_request_status(
        self, prompt_request_id: str, status: PromptRequestStatus
    ) -> None:
        sql = """
            UPDATE prompt_request
            SET status = :status,
                updated_at = CURRENT_TIMESTAMP
            WHERE prompt_request_id = :prompt_request_id
        """
        params = {
            'prompt_request_id': prompt_request_id,
            'status': status,
        }
        self._postgres_client.execute(
            sql,
            params,
        )
