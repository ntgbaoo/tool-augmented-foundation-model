from typing import ClassVar

from fastapi import status

from model_service.src.exception.base import AppError, ErrorCode

INTERNAL_DEFAULT_ERROR = 'Internal error. Please try again later.'
MODEL_NOT_SUPPORT = 'Requested model not support'


class ModelServiceException(AppError):
    """Raised when inference or fine-tune fails inside the model service."""

    status_code: ClassVar[int] = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_user_error_message: ClassVar[str] = INTERNAL_DEFAULT_ERROR


class ModelNotSupportException(AppError):
    """Raised when the requested model cannot run inference."""

    status_code: ClassVar[int] = status.HTTP_404_NOT_FOUND
    error_code: ClassVar[ErrorCode] = ErrorCode.MODEL_NOT_SUPPORT
    default_user_error_message: ClassVar[str] = MODEL_NOT_SUPPORT


class S3ModelWeightResolverInvalidPath(AppError):
    """Raised when path provided to model resolver is not a valid path: empty folder or not a directory."""

    status_code: ClassVar[int] = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_user_error_message: ClassVar[str] = INTERNAL_DEFAULT_ERROR
