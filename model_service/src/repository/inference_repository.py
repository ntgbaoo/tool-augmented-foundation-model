from abc import ABC, abstractmethod
from typing import Optional
from uuid import UUID

from model_service.src.dto.request.inference_request import InferenceRequest
from model_service.src.model.inference_model import (
    InferenceRequestModel,
    InferenceRequestStatus,
    InferenceResponseModel,
)
from model_service.src.service.model.model_definition.base import InferenceResponseBase


class InferenceRepository(ABC):
    """Stores inference requests and their results."""

    @abstractmethod
    def initialize_request(
        self,
        inference_request_id: UUID,
        request: InferenceRequest,
    ) -> InferenceRequestModel:
        """Persist a new inference request.

        Args:
            inference_request_id: Id assigned by the controller.
            request: Submit body for the selected model.

        Returns:
            InferenceRequestModel: The stored request.
        """
        ...

    @abstractmethod
    def get_request(self, inference_request_id: UUID) -> InferenceRequestModel:
        """Load one inference request.

        Args:
            inference_request_id: Id of the stored request.

        Returns:
            InferenceRequestModel: The stored request.
        """
        ...

    @abstractmethod
    def complete_inference_request(
        self,
        inference_request_id: UUID,
        status: InferenceRequestStatus,
        inference_response: Optional[InferenceResponseBase],
        has_failure: bool,
        failure_reason: Optional[str] = None,
    ) -> InferenceResponseModel:
        """Store the inference result and update the request status.

        Args:
            inference_request_id: Id of the stored request.
            status: Status to set on the request.
            inference_response: Prediction, or ``None`` when inference failed.
            has_failure: Whether the result is a failure.
            failure_reason: Why inference failed.

        Returns:
            InferenceResponseModel: The stored response.
        """
        ...
