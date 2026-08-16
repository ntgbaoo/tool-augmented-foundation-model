import pytest
from fastapi.testclient import TestClient
from server.src.main import create_app


@pytest.fixture
def client():
    app = create_app()
    return TestClient(app)


def test_health_endpoint_returns_200(client):
    response = client.get('/health')
    assert response.status_code == 200


def test_health_endpoint_response_shape(client):
    response = client.get('/health')
    body = response.json()

    assert isinstance(body, dict)


def test_health_endpoint_uses_correct_method(client):
    response = client.post('/health')
    assert response.status_code == 405
