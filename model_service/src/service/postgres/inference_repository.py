import logging
from typing import Optional
from uuid import UUID

from model_service.src.dto.request.inference_request import InferenceRequest
from model_service.src.exception.postgres_exception import PostgresException
from model_service.src.model.inference_model import (
    InferenceRequestModel,
    InferenceRequestStatus,
    InferenceResponseModel,
)
from model_service.src.repository.inference_repository import InferenceRepository
from model_service.src.service.model.model_definition.base import InferenceResponseBase
from model_service.src.service.postgres.postgres_client import PostgresClient


class InferenceRepositoryPostgres(InferenceRepository):
    """Postgres implementation of ``InferenceRepository``."""

    def __init__(self, postgres_client: PostgresClient) -> None:
        """Store the Postgres client used for inference queries."""
        super().__init__()
        self.postgres_client = postgres_client

    def initialize_request(
        self, inference_request_id: UUID, request: InferenceRequest
    ) -> InferenceRequestModel:
        """Persist a new inference request."""
        sql = """
        INSERT INTO public.inference_request (inference_request_id,model_id,model_specific_inference_request,origin)
        VALUES (
            :inference_request_id,
            :model_id,
            CAST(:model_specific_inference_request AS jsonb),
            :origin
        )
        RETURNING inference_request_id, status, model_id, model_specific_inference_request, origin, created_at, updated_at
        """

        param = {
            'inference_request_id': inference_request_id,
            'model_id': request.model_id,
            'model_specific_inference_request': request.model_specific_inference_request.model_dump_json(),
            'origin': request.origin,
        }

        row = self.postgres_client.execute_and_fetch_one(
            query=sql,
            params=param,
        )

        if row is None:
            raise PostgresException(
                f'InferenceRepositoryPostgres: Failed to save inference request '
                f'for request {inference_request_id}',
            )

        return InferenceRequestModel.model_validate(row)

    def get_request(self, inference_request_id: UUID) -> InferenceRequestModel:
        """Load one inference request."""
        sql = """
        SELECT inference_request_id,
               status,
               model_id,
               model_specific_inference_request,
               origin,
               created_at,
               updated_at
          FROM public.inference_request
         WHERE inference_request_id = :inference_request_id
        """
        param = {'inference_request_id': inference_request_id}
        row = self.postgres_client.execute_and_fetch_one(query=sql, params=param)

        if row is None:
            raise PostgresException(
                f'InferenceRepositoryPostgres: Failed to get inference request '
                f'for request {inference_request_id}',
            )

        return InferenceRequestModel.model_validate(row)

    def complete_inference_request(
        self,
        inference_request_id: UUID,
        status: InferenceRequestStatus,
        inference_response: Optional[InferenceResponseBase],
        has_failure: bool,
        failure_reason: Optional[str] = None,
    ) -> InferenceResponseModel:
        """Store the inference result and update the request status."""
        inference_response_model = None

        with self.postgres_client.transaction() as conn:
            request_sql = """
            UPDATE public.inference_request
               SET status = :status,
                   updated_at = CURRENT_TIMESTAMP
             WHERE inference_request_id = :inference_request_id
            """
            request_param = {
                'status': status.value,
                'inference_request_id': inference_request_id,
            }

            response_sql = """
            INSERT INTO public.inference_response (inference_request_id,model_specific_inference_response,has_failure,failure_reason)
            VALUES (
                :inference_request_id,
                CAST(:model_specific_inference_response AS jsonb),
                :has_failure,
                :failure_reason
            )
            RETURNING inference_response_id,inference_request_id,model_specific_inference_response,has_failure,failure_reason,created_at,updated_at
            """
            response_param = {
                'inference_request_id': inference_request_id,
                'model_specific_inference_response': (
                    None
                    if inference_response is None
                    else inference_response.model_dump_json()
                ),
                'has_failure': has_failure,
                'failure_reason': failure_reason,
            }

            logging.info(
                f'InferenceRepositoryPostgres: Updating status of request {inference_request_id}'
            )
            self.postgres_client.execute(
                query=request_sql, params=request_param, conn=conn
            )

            logging.info(
                f'InferenceRepositoryPostgres: Creating inference response {inference_request_id}'
            )
            row = self.postgres_client.execute_and_fetch_one(
                query=response_sql, params=response_param, conn=conn
            )
            if row is None:
                raise PostgresException(
                    f'InferenceRepositoryPostgres: Failed to save inference response '
                    f'for request {inference_request_id}',
                )
            inference_response_model = InferenceResponseModel.model_validate(row)

        return inference_response_model
