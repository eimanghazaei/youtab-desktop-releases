from app.main import app
from fastapi.testclient import TestClient


def test_memory_health_is_not_an_unauthenticated_provider_inventory() -> None:
    response = TestClient(app).get("/v1/memory/health")

    assert response.status_code in {401, 403}
    assert "embedding_provider" not in response.text
