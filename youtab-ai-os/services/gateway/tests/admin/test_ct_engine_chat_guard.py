"""Guard test — ``POST /v1/engines/{engine_id}/chat`` is super_admin-only.

Owner decision: the direct-engine-test route is KEPT (not removed/disabled),
but its guard is tightened from ``get_current_user`` (any authenticated user)
to ``require_role("super_admin")``. This proves a non-owner is refused with 403
*before* reaching ``chat_via_engine``, while a super_admin still passes the
guard.

Isolated: a minimal app mounts only the engines ``public_router``;
``get_current_user`` is overridden to inject roles; ``chat_via_engine`` is
mocked so the test never makes a network call.
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.admin import engine_service as svc
from app.admin.engines_routes import public_router
from app.auth.dependencies import get_current_user


def _client(role: str) -> TestClient:
    app = FastAPI()
    app.include_router(public_router)
    # require_role("super_admin") depends on get_current_user; overriding it
    # lets us drive the guard with an arbitrary role, no real token needed.
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "u",
        "email": "u@example.test",
        "role": role,
    }
    return TestClient(app)


def test_ct_engine_chat_rejects_admin_role_403():
    """A plain admin (not owner) is blocked before the handler runs."""
    r = _client("admin").post("/v1/engines/eco/chat", json={"message": "hi"})
    assert r.status_code == 403
    assert r.json()["detail"] == "insufficient_permissions"


def test_ct_engine_chat_rejects_operator_role_403():
    """Any lower admin-tier role is likewise refused (exact-match guard)."""
    r = _client("operator").post("/v1/engines/eco/chat", json={"message": "hi"})
    assert r.status_code == 403


def test_ct_engine_chat_super_admin_passes_guard(monkeypatch):
    """super_admin clears the guard and reaches the (mocked) chat path."""

    async def _fake_chat(*_a, **_k):
        return {"display_name": "Eco v.01", "message": "ok"}

    monkeypatch.setattr(svc, "chat_via_engine", _fake_chat)
    r = _client("super_admin").post("/v1/engines/eco/chat", json={"message": "hi"})
    assert r.status_code == 200
    assert r.json()["display_name"] == "Eco v.01"
