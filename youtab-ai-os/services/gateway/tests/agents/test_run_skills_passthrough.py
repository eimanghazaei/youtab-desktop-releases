"""``POST /v1/agents/run`` forwards a selected skill set to the engine.

The composer's ``/`` skill palette sends ``skills: [name, ...]``. The engine's
create-run already accepts a ``skills`` array and loads only skills in its own
registry; the gateway must forward the selection (sanitised) rather than drop
it, and reject a malformed shape at the control plane.
"""

from __future__ import annotations

import pytest
from app.auth.dependencies import get_current_user
from fastapi.testclient import TestClient


def _principal():
    return {
        "user_id": "u_caller",
        "username": "caller",
        "role": "operator",
        "tenant_id": "tenant-001",
        "must_change_password": False,
        "mfa_enabled": False,
        "language": None,
    }


@pytest.fixture()
def client_and_capture(monkeypatch):
    from app.main import app

    captured: dict[str, object] = {}

    class _FakeConnector:
        async def create_run(self, **kwargs):
            captured.update(kwargs)
            return {"run_id": "run-1", "status": "queued"}

    monkeypatch.setattr(
        "app.agents.engine_delegate.get_runtime_connector", lambda: _FakeConnector()
    )
    app.dependency_overrides[get_current_user] = _principal
    try:
        yield TestClient(app), captured
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_selected_skills_are_forwarded_sanitised(client_and_capture):
    client, captured = client_and_capture
    resp = client.post(
        "/v1/agents/run",
        json={"agent": "planner", "task": "do it", "skills": ["research", " ", "github", ""]},
    )
    assert resp.status_code == 200
    # Blank entries dropped; order preserved; identity still server-derived.
    assert captured["skills"] == ["research", "github"]
    assert captured["user_id"] == "u_caller"


def test_absent_skills_forwards_none(client_and_capture):
    client, captured = client_and_capture
    resp = client.post("/v1/agents/run", json={"agent": "planner", "task": "do it"})
    assert resp.status_code == 200
    assert captured["skills"] is None


def test_malformed_skills_is_rejected(client_and_capture):
    client, _ = client_and_capture
    resp = client.post(
        "/v1/agents/run",
        json={"agent": "planner", "task": "do it", "skills": "research"},
    )
    assert resp.status_code == 422
