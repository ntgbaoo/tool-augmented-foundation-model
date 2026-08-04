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

    # Adjust based on your actual HealthyCheckController.response_model fields
    assert isinstance(body, dict)


def test_health_endpoint_uses_correct_method(client):
    # e.g. if only GET is allowed, POST should 405
    response = client.post('/health')
    assert response.status_code == 405
