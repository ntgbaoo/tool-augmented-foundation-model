import logging
from typing import List

from sqlalchemy.engine import Connection

from chatbot.src.dto.request.prompt_request import PromptRequest
from chatbot.src.dto.response.prompt_streaming_response import (
    PromptStreamingEventResponse,
)
from chatbot.src.exception.postgres_exception import PostgresException
from chatbot.src.exception.prompt_exception import ConversationNotOwnedException
from chatbot.src.model.media_model import MediaModel
from chatbot.src.model.prompt_model import (
    ConversationModel,
    PromptEventModel,
    PromptRequestModel,
    PromptRequestResponsePairModel,
    PromptRequestStatus,
    PromptResponseModel,
)
from chatbot.src.repository.prompt_repository import PromptRepositoryBase
from chatbot.src.service.postgres.postgres_client import PostgresClient


class PromptRepositoryPostgres(PromptRepositoryBase):
    def __init__(self, postgres_client: PostgresClient):
        self._postgres_client = postgres_client

    def initialize_prompt_request(
        self, prompt_request: PromptRequest
    ) -> tuple[PromptRequestModel, List[MediaModel]]:
        """Insert a prompt request and optional media.

        When ``conversation_id`` is omitted, Postgres assigns a new conversation.
        When it is set, the conversation must already belong to ``fingerprint_id``.

        Args:
            prompt_request (PromptRequest): Submit payload including fingerprint
                and optional conversation id.

        Returns:
            tuple[PromptRequestModel, List[MediaModel]]: Persisted request and media rows.

        Raises:
            ConversationNotOwnedException: If the conversation id is not bound to
                the given fingerprint.
            PostgresException: If the insert returns no row.
        """
        if prompt_request.conversation_id is None:
            prompt_sql = """
                INSERT INTO prompt_request (prompt, fingerprint_id)
                VALUES (:prompt, :fingerprint_id)
                RETURNING
                    fingerprint_id,
                    prompt_request_id,
                    conversation_id,
                    prompt,
                    status,
                    error_message,
                    created_at,
                    updated_at
            """
            prompt_sql_params = {
                'prompt': prompt_request.prompt,
                'fingerprint_id': prompt_request.fingerprint_id,
            }
        else:
            prompt_sql = """
                INSERT INTO prompt_request (prompt, fingerprint_id, conversation_id)
                VALUES (:prompt, :fingerprint_id, :conversation_id)
                RETURNING
                    fingerprint_id,
                    prompt_request_id,
                    conversation_id,
                    prompt,
                    status,
                    error_message,
                    created_at,
                    updated_at
            """
            prompt_sql_params = {
                'prompt': prompt_request.prompt,
                'fingerprint_id': prompt_request.fingerprint_id,
                'conversation_id': prompt_request.conversation_id,
            }

        media_sql = """
            INSERT INTO request_media (prompt_request_id, content_type, data, kind)
            VALUES (:prompt_request_id, :content_type, :data, :kind)
            RETURNING request_media_id, prompt_request_id, content_type, data, kind, created_at
        """
        logging.info('PromptRepositoryPostgres: Initializing prompt request')

        with self._postgres_client.transaction() as conn:
            if prompt_request.conversation_id is not None:
                self._assert_conversation_owned(
                    conn,
                    fingerprint_id=prompt_request.fingerprint_id,
                    conversation_id=prompt_request.conversation_id,
                )
            prompt_row = self._postgres_client.execute_and_fetch_one_on(
                conn, prompt_sql, prompt_sql_params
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

    def _assert_conversation_owned(
        self,
        conn: Connection,
        fingerprint_id: str,
        conversation_id: str,
    ) -> None:
        """Reject a conversation id that is not bound to ``fingerprint_id``.

        Args:
            conn (Connection): Open transaction connection.
            fingerprint_id (str): Client fingerprint that must own the conversation.
            conversation_id (str): Conversation id from the submit request.

        Raises:
            ConversationNotOwnedException: If no matching prompt_request row exists.
        """
        sql = """
            SELECT prompt_request_id
              FROM prompt_request
             WHERE conversation_id = :conversation_id
               AND fingerprint_id = :fingerprint_id
             LIMIT 1
        """
        row = self._postgres_client.execute_and_fetch_one_on(
            conn,
            sql,
            {
                'conversation_id': conversation_id,
                'fingerprint_id': fingerprint_id,
            },
        )
        if row is None:
            raise ConversationNotOwnedException(
                'PromptRepositoryPostgres: conversation_id does not belong to '
                f'fingerprint_id {fingerprint_id}',
            )

    def get_prompt_request(self, prompt_request_id: str) -> PromptRequestModel:
        sql = """
            SELECT
                fingerprint_id,
                prompt_request_id,
                conversation_id,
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

    def get_conversation(
        self, fingerprint_id: str, conversation_id: str
    ) -> ConversationModel:
        """Return completed request-response pairs for a conversation.

        Args:
            fingerprint_id (str): Client fingerprint that owns the conversation.
            conversation_id (str): Conversation to load.

        Returns:
            ConversationModel: Completed pairs in chronological order. Empty
            when the conversation has no completed turns yet.
        """
        sql = """
            SELECT req.fingerprint_id,
                   req.conversation_id,
                   req.prompt_request_id,
                   req.prompt,
                   req.status,
                   req.error_message,
                   req.created_at AS req_created_at,
                   req.updated_at,
                   res.response,
                   res.prompt_response_id,
                   res.created_at AS res_created_at
              FROM prompt_request AS req
              JOIN prompt_response AS res
                ON req.prompt_request_id = res.prompt_request_id
             WHERE req.conversation_id = :conversation_id
               AND req.fingerprint_id = :fingerprint_id
               AND req.status = :status
          ORDER BY req.created_at ASC
        """
        params = {
            'conversation_id': conversation_id,
            'fingerprint_id': fingerprint_id,
            'status': PromptRequestStatus.COMPLETED.value,
        }

        rows = self._postgres_client.execute_and_fetch_all(
            sql,
            params,
        )

        conversation: List[PromptRequestResponsePairModel] = [
            PromptRequestResponsePairModel(
                index=index,
                request=PromptRequestModel(
                    fingerprint_id=row['fingerprint_id'],
                    prompt_request_id=row['prompt_request_id'],
                    conversation_id=row['conversation_id'],
                    prompt=row['prompt'],
                    status=row['status'],
                    error_message=row['error_message'],
                    created_at=row['req_created_at'],
                    updated_at=row['updated_at'],
                ),
                response=PromptResponseModel(
                    prompt_request_id=row['prompt_request_id'],
                    response=row['response'],
                    prompt_response_id=row['prompt_response_id'],
                    created_at=row['res_created_at'],
                ),
            )
            for index, row in enumerate(rows)
        ]

        return ConversationModel(
            conversation_id=conversation_id,
            conversation=conversation,
        )
