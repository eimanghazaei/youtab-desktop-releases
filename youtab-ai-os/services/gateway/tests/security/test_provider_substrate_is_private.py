"""Regression tests for keeping provider selection out of public contracts."""

import pytest
from app.auth.dependencies import get_current_user
from app.main import app
from app.youtab_chat.schemas import ChatMessageIn
from fastapi.testclient import TestClient
from pydantic import ValidationError


def _client_for(role: str) -> TestClient:
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "security-probe",
        "role": role,
        "tenant_id": "security-probe",
    }
    return TestClient(app)


def test_public_health_does_not_publish_provider():
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "3.3.0"}


def test_provider_catalogue_requires_authentication():
    app.dependency_overrides.clear()
    try:
        response = TestClient(app).get("/v1/providers")
        assert response.status_code in {401, 403}
    finally:
        app.dependency_overrides.clear()


def test_provider_catalogue_is_super_admin_only():
    try:
        denied = _client_for("operator").get("/v1/providers")
        assert denied.status_code == 403

        allowed = _client_for("super_admin").get("/v1/providers")
        assert allowed.status_code == 200
        assert set(allowed.json()) == {"default", "available"}
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize("field", ["provider", "engine", "model", "api_key"])
def test_chat_payload_refuses_client_selected_substrate(field: str):
    # Provider choice is server-owned; unknown payload fields must stay
    # fail-closed so a client cannot smuggle BYOK configuration into chat.
    with pytest.raises(ValidationError):
        ChatMessageIn.model_validate({"content": "hello", field: "attacker-controlled"})
