"""The agent-run memory scope belongs to the authenticated caller.

`POST /v1/agents/run` must never let the request body choose whose memories a
run reads or writes. The scope a run recalls under is `(tenant_id, user_id)`;
if the body could name that `user_id`, a caller could read — and, through
`mark_accessed`, write — another user's memory rows. Public signups all share
the `_public` tenant, so "another user in your tenant" is "any consumer user on
the platform".

AR-PROD-01 moved execution behind the engine: the route (`app.agents.routes`)
now delegates to `app.agents.engine_delegate.create_run`, which derives the
identity handed to the runtime **server-side** from the authenticated user via
`_identity(user)` and never reads `user_id` from the request body. That makes
the property stronger than the original SQL fix — the body field is ignored
outright rather than merely overridden — but the property is exactly the same,
and it must stay pinned on the real execution boundary.

So this test exercises the full real path (route → entitlement → `_identity` →
connector) and asserts what the connector is actually handed: the caller's own
scope, never the victim's, regardless of what the body names.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

AUTHENTICATED_USER = "u_authenticated_caller"
VICTIM_USER = "u_someone_else"


@pytest.fixture()
def agent_run_client(monkeypatch):
    """The route with authentication stubbed and the runtime captured.

    Only the two boundaries the assertion needs are replaced: who the caller
    is (``get_current_user``), and what identity the route hands the runtime
    (the connector's ``create_run``). The scope decision under test is made
    between them, in production code (``engine_delegate._identity``).
    """

    from app.auth.dependencies import get_current_user
    from app.main import app

    captured: dict[str, object] = {}

    class _FakeConnector:
        async def create_run(self, **kwargs):
            captured.update(kwargs)
            return {"run_id": "run-1", "status": "queued"}

    # The route reaches the runtime only through the connector; capturing it
    # here pins the identity the real ``_identity(user)`` derivation produces.
    monkeypatch.setattr(
        "app.agents.engine_delegate.get_runtime_connector",
        lambda: _FakeConnector(),
    )

    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": AUTHENTICATED_USER,
        "username": "caller",
        "role": "user",
        "tenant_id": "_public",
        "must_change_password": False,
        "mfa_enabled": False,
        "language": None,
    }
    try:
        yield TestClient(app), captured
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def _post(client, user_id: str):
    return client.post(
        "/v1/agents/run",
        json={"agent": "planner", "task": "what do you remember about me?", "user_id": user_id},
    )


def test_a_caller_cannot_name_another_users_memory_scope(agent_run_client):
    """The exploit, refused.

    A body naming the victim must not make the run read (or stamp) the victim's
    memory: the identity handed to the runtime is the authenticated caller's.
    """

    client, captured = agent_run_client

    response = _post(client, VICTIM_USER)

    assert response.status_code == 200
    assert captured["user_id"] == AUTHENTICATED_USER, (
        "the request body chose whose memories the agent run reads: " f"{captured['user_id']}"
    )
    assert captured["user_id"] != VICTIM_USER


def test_the_caller_still_reaches_their_own_memory(agent_run_client):
    """Fail-closed must not mean fail-useless."""

    client, captured = agent_run_client

    assert _post(client, AUTHENTICATED_USER).status_code == 200
    assert captured["user_id"] == AUTHENTICATED_USER


def test_an_omitted_user_id_still_scopes_to_the_caller(agent_run_client):
    client, captured = agent_run_client

    response = client.post(
        "/v1/agents/run",
        json={"agent": "planner", "task": "remember anything?"},
    )

    assert response.status_code in (200, 422)
    if response.status_code == 200:
        assert captured["user_id"] == AUTHENTICATED_USER


def test_the_tenant_still_comes_from_the_authenticated_user(agent_run_client):
    client, captured = agent_run_client

    _post(client, VICTIM_USER)

    assert captured["tenant_id"] == "_public"
