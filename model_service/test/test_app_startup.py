from unittest.mock import patch

from fastapi.testclient import TestClient

from model_service.src.main import create_app


@patch('model_service.src.main.ensure_schema')
def test_app_starts_and_health_endpoint(mock_ensure_schema):
    app = create_app()

    mock_ensure_schema.assert_called_once()
    with TestClient(app) as client:
        response = client.get('/health')

    assert response.status_code == 200
    assert response.json() == {'status': 'healthy'}
