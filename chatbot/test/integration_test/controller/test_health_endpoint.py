import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from chatbot.src.controller.health_check_controller import HealthyCheckController


@pytest.fixture
def client():
    controller = HealthyCheckController()
    app = FastAPI()
    app.add_api_route(
        path=controller.path,
        endpoint=controller.handle,
        methods=controller.methods,
    )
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
