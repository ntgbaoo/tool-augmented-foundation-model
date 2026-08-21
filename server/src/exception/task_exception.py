from fastapi import status
from server.src.exception.base import AppError, ErrorCode


class PromptTaskTimeoutException(AppError):
    """Raised when a prompt task times out."""

    status_code = status.HTTP_504_GATEWAY_TIMEOUT
    code = ErrorCode.TASK_TIMEOUT
