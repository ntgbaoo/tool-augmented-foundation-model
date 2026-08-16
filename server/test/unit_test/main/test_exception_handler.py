from fastapi import FastAPI
from fastapi.testclient import TestClient
from server.src.main import log_unhandled_exceptions


def test_log_unhandled_exceptions_returns_500_with_detail() -> None:
    app = FastAPI()
    app.add_exception_handler(Exception, log_unhandled_exceptions)

    @app.get('/boom')
    def boom() -> None:
        raise RuntimeError('something broke')

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get('/boom')

    assert response.status_code == 500
    assert response.json() == {'detail': 'something broke'}
