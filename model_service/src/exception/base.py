from enum import Enum
from typing import ClassVar

from fastapi import status

INTERNAL_USER_ERROR_MESSAGE = 'Internal server error'


class ErrorCode(Enum):
    r"""Error codes for the application."""

    INTERNAL_ERROR = 'INTERNAL_ERROR'
    TASK_TIMEOUT = 'TASK_TIMEOUT'
    MODEL_NOT_SUPPORT = 'MODEL_NOT_SUPPORT'


class AppError(Exception):
    """Base exception for the application."""

    status_code: ClassVar[int] = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_user_error_message: ClassVar[str] = INTERNAL_USER_ERROR_MESSAGE

    def __init__(
        self,
        internal_error_message: str,
        user_error_message: str | None = None,
    ):
        """Store the internal message and the message returned to the client.

        Args:
            internal_error_message: Detail written to logs.
            user_error_message: Client-facing detail. Uses the class default when omitted.
        """
        self.internal_error_message = internal_error_message
        self.user_error_message = (
            user_error_message
            if user_error_message is not None
            else self.default_user_error_message
        )
        super().__init__(internal_error_message)

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if cls is AppError:
            return

        missing = [
            attr
            for attr in ('error_code', 'status_code', 'default_user_error_message')
            if attr not in cls.__dict__
        ]
        if missing:
            raise TypeError(
                f'{cls.__name__} must define class attributes: {", ".join(missing)}',
            )
