"""``POST /v1/agents/run`` with engine=Auto falls through the ladder.

The engine catalogue reports availability with a reachability/credential probe,
so a rung can be catalogue-available yet rejected at create-run for an engine
SELECTION reason (e.g. ECO with no ``YOUTAB_ECO_MODEL`` tag -> 422
``eco_model_unconfigured``). The gateway must then dispatch the next available
rung (Amour) instead of failing the whole Auto run — capability-preserving and
never hard-coded to one engine. OCR/attachment context is injected into the task
before dispatch, so it rides whichever engine actually runs.
"""

from __future__ import annotations

import pytest
from app.agents.runtime_connector import AgentRuntimeError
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


async def _catalog_both_online(user):
    # engine_delegate.engine_catalog_rows returns the LIST of rows (it already
    # unwrapped the engine's {"engines": [...]} envelope), so the stub returns a
    # list too — a dict here would make the auto ladder iterate its keys.
    return [
        {
            "profile_id": "eco.v01",
            "public_label": "Eco v.01",
            "role": "economy",
            "availability": "online",
        },
        {
            "profile_id": "amour.v03",
            "public_label": "Amour v0.3",
            "role": "conversational",
            "availability": "online",
        },
    ]


@pytest.fixture()
def client_and_calls(monkeypatch):
    from app.main import app

    calls: list[str | None] = []

    class _FakeConnector:
        async def create_run(self, **kwargs):
            engine = kwargs.get("engine")
            calls.append(engine)
            # ECO is catalogue-available but has no model tag -> the real engine
            # answers 422 eco_model_unconfigured, surfaced as this product code.
            if engine == "eco.v01":
                raise AgentRuntimeError(
                    "engine_selection_unavailable", "engine: eco_model_unconfigured", 409
                )
            return {"run_id": "run-amour", "status": "queued"}

    monkeypatch.setattr(
        "app.agents.engine_delegate.get_runtime_connector", lambda: _FakeConnector()
    )
    # The catalogue the auto ladder reads (engine owns availability).
    monkeypatch.setattr("app.agents.engine_delegate.engine_catalog_rows", _catalog_both_online)
    app.dependency_overrides[get_current_user] = _principal
    try:
        yield TestClient(app), calls
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_auto_falls_through_to_amour_when_eco_is_unrunnable(client_and_calls):
    client, calls = client_and_calls
    resp = client.post(
        "/v1/agents/run", json={"agent": "planner", "task": "salam", "engine": "auto"}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["run_id"] == "run-amour"
    # ECO was tried first (ladder primary), then Amour served the run.
    assert calls == ["eco.v01", "amour.v03"]
    sel = body.get("engine_selection") or {}
    assert sel.get("selected_engine") == "Amour v0.3"
    assert sel.get("fallback_used") is True


def test_auto_raises_when_every_rung_is_unrunnable(monkeypatch):
    from app.main import app

    class _AllFail:
        async def create_run(self, **kwargs):
            raise AgentRuntimeError(
                "engine_selection_unavailable", "engine: eco_model_unconfigured", 409
            )

    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: _AllFail())
    monkeypatch.setattr("app.agents.engine_delegate.engine_catalog_rows", _catalog_both_online)
    app.dependency_overrides[get_current_user] = _principal
    try:
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post(
            "/v1/agents/run", json={"agent": "planner", "task": "salam", "engine": "auto"}
        )
        # No hidden default: when nothing in the ladder can serve, fail honestly.
        assert resp.status_code == 409
    finally:
        app.dependency_overrides.pop(get_current_user, None)


async def _catalog_eco_unavailable(user):
    return [
        {
            "profile_id": "eco.v01",
            "public_label": "Eco v.01",
            "role": "economy",
            "availability": "unavailable",
        },
        {
            "profile_id": "amour.v03",
            "public_label": "Amour v0.3",
            "role": "conversational",
            "availability": "online",
        },
    ]


def test_auto_marks_amour_as_fallback_even_when_eco_is_simply_unavailable(monkeypatch):
    # Finding: fallback status must be measured against the FULL ladder. When ECO
    # is unavailable, only Amour is a candidate (index 0), but it is still a
    # fallback of the ECO-first ladder and must not claim to be the ECO primary.
    from app.main import app

    calls: list[str | None] = []

    class _Conn:
        async def create_run(self, **kwargs):
            calls.append(kwargs.get("engine"))
            return {"run_id": "run-amour", "status": "queued"}

    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: _Conn())
    monkeypatch.setattr("app.agents.engine_delegate.engine_catalog_rows", _catalog_eco_unavailable)
    app.dependency_overrides[get_current_user] = _principal
    try:
        client = TestClient(app)
        resp = client.post(
            "/v1/agents/run", json={"agent": "planner", "task": "salam", "engine": "auto"}
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert calls == ["amour.v03"]  # ECO unavailable -> never even attempted
        sel = body.get("engine_selection") or {}
        assert sel.get("selected_engine") == "Amour v0.3"
        assert sel.get("fallback_used") is True  # truthful: not "ECO primary"
    finally:
        app.dependency_overrides.pop(get_current_user, None)


async def _catalog_eco_idless_amour_down(user):
    return [
        {"profile_id": "", "public_label": "Eco v.01", "role": "economy", "availability": "online"},
        {
            "profile_id": "amour.v03",
            "public_label": "Amour v0.3",
            "role": "conversational",
            "availability": "unavailable",
        },
    ]


def test_auto_fails_closed_when_only_available_rung_has_no_engine_id(monkeypatch):
    # The resolver marks the id-less ECO available, but there is no dispatchable
    # candidate. Auto must fail closed (409), never dispatch engine=None to the
    # runtime's hidden default under the ECO label.
    from app.main import app

    calls: list[str | None] = []

    class _Conn:
        async def create_run(self, **kwargs):
            calls.append(kwargs.get("engine"))
            return {"run_id": "should-not-happen", "status": "queued"}

    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: _Conn())
    monkeypatch.setattr(
        "app.agents.engine_delegate.engine_catalog_rows", _catalog_eco_idless_amour_down
    )
    app.dependency_overrides[get_current_user] = _principal
    try:
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post(
            "/v1/agents/run", json={"agent": "planner", "task": "salam", "engine": "auto"}
        )
        assert resp.status_code == 409, resp.text
        assert calls == []  # never dispatched — fail closed, not hidden default
    finally:
        app.dependency_overrides.pop(get_current_user, None)
