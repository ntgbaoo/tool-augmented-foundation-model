from typing import ClassVar

from fastapi import status

from model_service.src.exception.base import AppError, ErrorCode

MODEL_SERVICE_USER_ERROR_MESSAGE = 'Internal error. Please try again later.'
MODEL_NOT_SUPPORT = 'Requested model not support'


class InferenceServiceException(AppError):
    """Raised when inference fails inside the model service."""

    status_code: ClassVar[int] = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_user_error_message: ClassVar[str] = MODEL_SERVICE_USER_ERROR_MESSAGE


class ModelNotSupportException(AppError):
    """Raised when the requested model cannot run inference."""

    status_code: ClassVar[int] = status.HTTP_404_NOT_FOUND
    error_code: ClassVar[ErrorCode] = ErrorCode.MODEL_NOT_SUPPORT
    default_user_error_message: ClassVar[str] = MODEL_NOT_SUPPORT
