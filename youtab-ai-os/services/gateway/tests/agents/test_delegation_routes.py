from __future__ import annotations

import pytest
from app.auth.dependencies import get_current_user
from fastapi import HTTPException
from fastapi.testclient import TestClient


def principal(*, user_id: str = "user-001", role: str = "operator") -> dict[str, object]:
    return {
        "user_id": user_id,
        "username": f"{user_id}@example.test",
        "role": role,
        "tenant_id": "tenant-001",
        "must_change_password": False,
        "mfa_enabled": False,
        "language": None,
    }


def test_only_super_admin_can_mint_agent_registry_authority(monkeypatch) -> None:
    from app.main import app

    called = False

    def fake_register(**kwargs):
        nonlocal called
        called = True
        return kwargs

    monkeypatch.setattr("app.agents.routes.register_agent", fake_register)
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        response = TestClient(app).post(
            "/v1/agents/register",
            json={
                "name": "attacker-agent",
                "description": "must not be created",
                "system_prompt": "claim authority",
                "capabilities": ["mint_credentials"],
            },
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert response.status_code == 403
    assert called is False


@pytest.mark.asyncio
async def test_run_inspection_is_user_scoped_inside_the_tenant(monkeypatch) -> None:
    """Run inspection is engine-delegated and identity-scoped (AR-PROD-01).

    ``get_run`` forwards the caller's server-derived identity to the engine,
    which authorises per ``(tenant, user)``: the owner sees the run; anyone else
    — including another user in the same tenant — gets not-found (404), never
    another user's run. The gateway must surface that 404 rather than a leak.
    """
    from app.agents import runtime_connector as rc
    from app.agents.routes import get_run

    class _FakeConnector:
        def __init__(self):
            self.calls: list[dict] = []

        async def get_run(self, run_id, **identity):
            self.calls.append({"run_id": run_id, **identity})
            if identity["tenant_id"] == "tenant-001" and identity["user_id"] == "user-001":
                return {"run_id": run_id, "task": "private task", "status": "blocked"}
            raise rc.AgentRuntimeError("run_not_found", "not found", 404)

    conn = _FakeConnector()
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)

    own = await get_run("run-001", user=principal())
    assert own["task"] == "private task"
    # The identity forwarded is the authenticated caller's, never a client value.
    assert conn.calls[0]["tenant_id"] == "tenant-001"
    assert conn.calls[0]["user_id"] == "user-001"

    with pytest.raises(HTTPException) as refused:
        await get_run("run-001", user=principal(user_id="user-002"))
    assert refused.value.status_code == 404


@pytest.mark.asyncio
async def test_cancel_uses_only_authenticated_tenant_and_user(monkeypatch) -> None:
    from app.agents.routes import cancel_goal_run

    captured = {}

    def fake_cancel(**kwargs):
        captured.update(kwargs)
        return "cancelled"

    monkeypatch.setattr("app.agents.routes.request_cancel", fake_cancel)
    result = await cancel_goal_run("run-001", user=principal())

    assert result == {"run_id": "run-001", "status": "cancelled"}
    assert captured == {
        "run_id": "run-001",
        "tenant_id": "tenant-001",
        "user_id": "user-001",
        "requested_by_user_id": "user-001",
    }
