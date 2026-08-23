from fastapi import FastAPI, status
from fastapi.testclient import TestClient
from server.src.exception.base import ErrorCode
from server.src.exception.llm_exception import (
    LLMProviderException,
    LLMUnsupportedProviderException,
)
from server.src.exception.postgres_exception import PostgresException
from server.src.exception.task_exception import PromptTaskTimeoutException
from server.src.main import global_exception_handler


def test_app_error_subclass_has_fixed_status_and_code() -> None:
    exc = LLMProviderException('Gemini failed')

    assert exc.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert exc.code == ErrorCode.INTERNAL_ERROR
    assert exc.message == 'Gemini failed'
    assert str(exc) == 'Gemini failed'


def test_postgres_exception_message() -> None:
    exc = PostgresException('database failed')

    assert exc.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert exc.code == ErrorCode.INTERNAL_ERROR
    assert exc.message == 'database failed'


def test_prompt_task_timeout_exception_message() -> None:
    exc = PromptTaskTimeoutException('request-id')

    assert exc.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert exc.code == ErrorCode.TASK_TIMEOUT
    assert exc.message == 'request-id'


def test_global_exception_handler_returns_app_error_payload() -> None:
    app = FastAPI()
    app.add_exception_handler(Exception, global_exception_handler)

    @app.get('/llm-error')
    def llm_error() -> None:
        raise LLMUnsupportedProviderException('bad provider')

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get('/llm-error')

    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert response.json() == {
        'code': ErrorCode.INTERNAL_ERROR.value,
        'detail': 'bad provider',
    }


def test_global_exception_handler_returns_500_for_unhandled_errors() -> None:
    app = FastAPI()
    app.add_exception_handler(Exception, global_exception_handler)

    @app.get('/boom')
    def boom() -> None:
        raise RuntimeError('something broke')

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get('/boom')

    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert response.json() == {
        'code': ErrorCode.INTERNAL_ERROR.value,
        'detail': 'Internal server error',
    }


def test_global_exception_handler_returns_504_for_task_timeout() -> None:
    app = FastAPI()
    app.add_exception_handler(Exception, global_exception_handler)

    @app.get('/timeout')
    def timeout() -> None:
        raise PromptTaskTimeoutException('timed out')

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get('/timeout')

    assert response.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert response.json() == {
        'code': ErrorCode.TASK_TIMEOUT.value,
        'detail': 'timed out',
    }
