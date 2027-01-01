"""The user dashboard must resolve the account from the session, not the username.

Regression guard for a real bug: ``/v1/user/dashboard`` used to take the
authenticated username (an email for self-signup accounts) and pass it to
``user_dashboard`` as if it were a ``User.id`` (a UUID). The lookup
``User.id == <email>`` never matched, so every real user got
``user_not_found``. It also special-cased ``username == "admin"`` to a
hard-coded ``user_admin`` id, which returned a *different* account's
dashboard — the legacy bootstrap row — instead of the caller's own.

The fix resolves the caller from the session's ``user_id`` (the JWT ``sub``
already carries the real UUID) and deletes the username mapping.

The tests exercise the route through FastAPI's ``TestClient`` so the real
``Depends(get_current_user)`` boundary is in the request path: the
unauthenticated case is asserted to 401, and authenticated cases prove the
exact ``user_id`` the service receives. A regression that removes the auth
dependency or reintroduces the username-as-id bug cannot stay green.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.auth.dependencies import get_current_user
from app.userpanel import routes as userpanel_routes
from app.userpanel.routes import router


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Record every argument ``user_dashboard`` is called with."""
    calls: list[object] = []

    def _fake_user_dashboard(user_id: str) -> dict:
        calls.append(user_id)
        return {"ok": True, "user_id": user_id}

    monkeypatch.setattr(userpanel_routes, "user_dashboard", _fake_user_dashboard)
    return calls


def _client(principal: dict | None) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    if principal is not None:
        app.dependency_overrides[get_current_user] = lambda: principal
    return TestClient(app, raise_server_exceptions=True)


def test_dashboard_rejects_unauthenticated_requests(captured: list[object]) -> None:
    """No credentials -> 401, and the service is never reached."""
    response = _client(None).get("/v1/user/dashboard")
    assert response.status_code == 401
    assert captured == []


def test_dashboard_passes_the_session_user_id(captured: list[object]) -> None:
    """The service receives the session's user_id, not the username."""
    response = _client({"user_id": "uuid-a", "username": "alice@example.com"}).get(
        "/v1/user/dashboard"
    )
    assert response.status_code == 200
    assert captured == ["uuid-a"]


def test_admin_username_does_not_switch_account(captured: list[object]) -> None:
    """A caller whose username is 'admin' still resolves to their own id.

    The old code mapped ``username == "admin"`` to a hard-coded
    ``user_admin`` id, returning the legacy bootstrap account's dashboard.
    """
    response = _client({"user_id": "uuid-admin", "username": "admin"}).get("/v1/user/dashboard")
    assert response.status_code == 200
    assert captured == ["uuid-admin"]


def test_two_principals_resolve_to_their_own_accounts(
    captured: list[object],
) -> None:
    """Two callers never collapse onto the same id (no cross-user leak)."""
    _client({"user_id": "uuid-a", "username": "alice@example.com"}).get("/v1/user/dashboard")
    _client({"user_id": "uuid-b", "username": "bob@example.com"}).get("/v1/user/dashboard")
    assert captured == ["uuid-a", "uuid-b"]
    assert "user_admin" not in captured
