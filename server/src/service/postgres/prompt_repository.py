import logging
from typing import List

from server.src.dto.request.prompt_request import PromptRequest
from server.src.dto.response.prompt_streaming_response import (
    PromptStreamingEventResponse,
)
from server.src.exception.postgres_exception import PostgresException
from server.src.model.media_model import MediaModel
from server.src.model.prompt_model import (
    PromptEventModel,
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
    ) -> tuple[PromptRequestModel, List[MediaModel]]:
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

        media_sql = """
            INSERT INTO request_media (prompt_request_id, content_type, data, kind)
            VALUES (:prompt_request_id, :content_type, :data, :kind)
            RETURNING request_media_id, prompt_request_id, content_type, data, kind, created_at
        """
        logging.info('PromptRepositoryPostgres: Initializing prompt request')

        with self._postgres_client.transaction() as conn:
            prompt_row = self._postgres_client.execute_and_fetch_one_on(
                conn, prompt_sql, {'prompt': prompt_request.prompt}
            )
            if prompt_row is None:
                raise PostgresException(
                    'PromptRepositoryPostgres: Failed to initialize prompt request',
                )

            media_rows: List[dict] = []
            if prompt_request.media:
                params_list = [
                    {
                        'prompt_request_id': prompt_row['prompt_request_id'],
                        'content_type': item.content_type,
                        'data': item.data,
                        'kind': item.kind.value,
                    }
                    for item in prompt_request.media
                ]
                media_rows = self._postgres_client.executemany_and_fetch_all_on(
                    conn,
                    media_sql,
                    params_list,
                )

        return (
            PromptRequestModel.model_validate(prompt_row),
            [MediaModel.model_validate(r) for r in media_rows],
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

    def add_prompt_event(
        self, prompt_request_id: str, event: PromptStreamingEventResponse
    ) -> PromptEventModel:
        """See ``PromptRepositoryBase.add_prompt_event``."""
        prompt_event_sql = """
            INSERT INTO prompt_event (prompt_request_id, seq, event)
            VALUES (
                :prompt_request_id,
                (
                    SELECT COALESCE(MAX(seq), 0) + 1
                    FROM prompt_event
                    WHERE prompt_request_id = :prompt_request_id
                ),
                CAST(:event AS JSONB)
            )
            RETURNING created_at, seq
        """
        prompt_event_params = {
            'prompt_request_id': prompt_request_id,
            'event': event.model_dump_json(),
        }
        row = self._postgres_client.execute_and_fetch_one(
            prompt_event_sql, prompt_event_params
        )
        if row is None:
            raise RuntimeError('Failed to persist prompt event')
        return PromptEventModel(
            prompt_request_id=prompt_request_id,
            event=event,
            created_at=row['created_at'],
            seq=row['seq'],
        )

    def get_all_prompt_events(self, prompt_request_id: str) -> List[PromptEventModel]:
        """See ``PromptRepositoryBase.get_all_prompt_events``."""
        sql = """
            SELECT prompt_request_id,
                   seq,
                   event,
                   created_at
              FROM prompt_event
             WHERE prompt_request_id = :prompt_request_id
             ORDER BY seq ASC
        """
        params = {
            'prompt_request_id': prompt_request_id,
        }
        rows = self._postgres_client.execute_and_fetch_all(
            sql,
            params,
        )
        if rows is None:
            raise PostgresException(
                f'PromptRepositoryPostgres: Failed to load prompt events '
                f'for request {prompt_request_id}',
            )
        return [PromptEventModel.model_validate(row) for row in rows]
