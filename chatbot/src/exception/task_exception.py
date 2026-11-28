from typing import ClassVar

from fastapi import status

from chatbot.src.exception.base import AppError, ErrorCode

TASK_TIMEOUT_USER_ERROR_MESSAGE = 'Request timed out. Please try again later.'


class PromptTaskTimeoutException(AppError):
    """Raised when a prompt task times out."""

    status_code: ClassVar[int] = status.HTTP_504_GATEWAY_TIMEOUT
    error_code: ClassVar[ErrorCode] = ErrorCode.TASK_TIMEOUT
    default_user_error_message: ClassVar[str] = TASK_TIMEOUT_USER_ERROR_MESSAGE
