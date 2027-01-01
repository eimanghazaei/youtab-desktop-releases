"""/v1/agents engine-selection surface: catalogue + create-run forwarding.

Covers the product API seam (auth, projection, honest manual-unavailable) with
the engine mocked. The pure resolver/projection are covered in
``test_engine_selection`` / ``test_engine_catalog``.
"""

from __future__ import annotations

from app.agents.runtime_connector import AgentRuntimeError
from app.auth.dependencies import get_current_user
from fastapi.testclient import TestClient


def principal(role: str = "operator") -> dict[str, object]:
    return {
        "user_id": "user-001",
        "username": "user-001@example.test",
        "role": role,
        "tenant_id": "tenant-001",
        "must_change_password": False,
        "mfa_enabled": False,
        "language": None,
    }


ENGINE_ROWS = [
    {
        "profile_id": "eco.v01",
        "public_label": "Eco v.01",
        "display_name": "Eco",
        "display_version": "v.01",
        "role": "economy",
        "availability": "online",
        "supported_modalities": ["text"],
    },
    {
        "profile_id": "amour.v03",
        "public_label": "Amour v0.3",
        "display_name": "Amour",
        "display_version": "v0.3",
        "role": "conversational",
        "availability": "unavailable",
        "supported_modalities": ["text"],
    },
]


async def _fake_rows(user):  # matches engine_delegate.engine_catalog_rows
    return ENGINE_ROWS


def test_engines_catalogue_is_projected_and_provider_free(monkeypatch):
    from app.main import app

    monkeypatch.setattr("app.agents.engine_delegate.engine_catalog_rows", _fake_rows)
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        resp = TestClient(app).get("/v1/agents/engines")
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert resp.status_code == 200
    body = resp.json()
    assert body["default_mode"] == "auto"
    labels = {e["public_label"] for e in body["engines"]}
    assert {"Eco v.01", "Amour v0.3"} <= labels
    assert "deepseek" not in resp.text.lower() and "ollama" not in resp.text.lower()


def test_engines_health_booleans(monkeypatch):
    from app.main import app

    monkeypatch.setattr("app.agents.engine_delegate.engine_catalog_rows", _fake_rows)
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        resp = TestClient(app).get("/v1/agents/engines/health")
    finally:
        app.dependency_overrides.pop(get_current_user, None)
    assert resp.status_code == 200
    by = {e["public_label"]: e["availability"] for e in resp.json()["engines"]}
    assert by["Eco v.01"] == "online" and by["Amour v0.3"] == "unavailable"


class _FakeConn:
    def __init__(self):
        self.create_kwargs = None

    async def create_run(self, **kwargs):
        self.create_kwargs = kwargs
        return {"run_id": "run-1", "status": "queued"}


class _MalformedCreateConn(_FakeConn):
    def __init__(self, payload):
        super().__init__()
        self.payload = payload

    async def create_run(self, **kwargs):
        self.create_kwargs = kwargs
        return self.payload


def test_create_run_forwards_resolved_engine(monkeypatch):
    from app.main import app

    conn = _FakeConn()
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr("app.agents.engine_delegate.engine_catalog_rows", _fake_rows)
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        resp = TestClient(app).post(
            "/v1/agents/run", json={"agent": "default", "task": "hello", "engine": "Eco v.01"}
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert resp.status_code == 200
    # The engine received the resolved profile id, never a provider/model.
    assert conn.create_kwargs["engine"] == "eco.v01"
    sel = resp.json()["engine_selection"]
    assert sel["selected_engine"] == "Eco v.01"
    assert sel["selection_mode"] == "manual"
    assert sel["available"] is True


def test_create_run_manual_unavailable_is_refused_not_swapped(monkeypatch):
    from app.main import app

    conn = _FakeConn()
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr("app.agents.engine_delegate.engine_catalog_rows", _fake_rows)
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        resp = TestClient(app).post(
            "/v1/agents/run", json={"agent": "default", "task": "hi", "engine": "Amour v0.3"}
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    # Amour is unavailable -> honest 409, and the engine was never asked to run.
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "engine_unavailable"
    assert conn.create_kwargs is None


def test_create_run_auto_forwards_available_engine(monkeypatch):
    from app.main import app

    conn = _FakeConn()
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr("app.agents.engine_delegate.engine_catalog_rows", _fake_rows)
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        resp = TestClient(app).post(
            "/v1/agents/run", json={"agent": "default", "task": "hello", "engine": "auto"}
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert resp.status_code == 200
    # Auto over {Eco online, Amour down} -> Eco.
    assert conn.create_kwargs["engine"] == "eco.v01"
    assert resp.json()["engine_selection"]["selected_engine"] == "Eco v.01"


async def _no_rows(user):
    # Engine unreachable / all profiles disabled -> honest empty catalogue.
    return []


def test_create_run_auto_all_unavailable_fails_closed_no_engine_invoked(monkeypatch):
    # Owner §1: Auto over a catalogue with nothing available must FAIL CLOSED with
    # engine_unavailable, and the connector must NEVER be asked to run — proving no
    # unspecified engine/provider is invoked outside the authoritative catalogue.
    from app.main import app

    conn = _FakeConn()
    down = [dict(r, availability="unavailable") for r in ENGINE_ROWS]

    async def _down_rows(user):
        return down

    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr("app.agents.engine_delegate.engine_catalog_rows", _down_rows)
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        resp = TestClient(app).post(
            "/v1/agents/run", json={"agent": "default", "task": "hi", "engine": "auto"}
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "engine_unavailable"
    assert conn.create_kwargs is None


def test_create_run_auto_empty_catalogue_fails_closed_no_engine_invoked(monkeypatch):
    # Same guarantee when the engine returns an empty catalogue entirely.
    from app.main import app

    conn = _FakeConn()
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr("app.agents.engine_delegate.engine_catalog_rows", _no_rows)
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        resp = TestClient(app).post(
            "/v1/agents/run", json={"agent": "default", "task": "hi", "engine": "auto"}
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "engine_unavailable"
    assert conn.create_kwargs is None


def test_create_run_without_engine_field_is_unchanged(monkeypatch):
    from app.main import app

    conn = _FakeConn()
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr("app.agents.engine_delegate.engine_catalog_rows", _fake_rows)
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        resp = TestClient(app).post("/v1/agents/run", json={"agent": "default", "task": "hi"})
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert resp.status_code == 200
    # No engine field -> no override forwarded, no engine_selection attached.
    assert conn.create_kwargs["engine"] is None
    assert "engine_selection" not in resp.json()


def test_idempotency_key_is_bound_to_authenticated_principal_at_both_boundaries(monkeypatch):
    from app.agents import idempotency
    from app.main import app

    conn = _FakeConn()
    observed = {}

    def lookup(*, tenant_id, user_id, key, digest):
        observed.update(tenant_id=tenant_id, user_id=user_id, key=key)
        assert digest
        return idempotency.RequestLookup(idempotency.LookupStatus.ABSENT)

    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr("app.agents.engine_delegate.idempotency.lookup_request", lookup)
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.reserve_request",
        lambda **kwargs: idempotency.RequestLookup(
            idempotency.LookupStatus.RESERVED, reservation_token="reservation-token"
        ),
    )
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.finalize_request",
        lambda **kwargs: idempotency.RequestLookup(
            idempotency.LookupStatus.MATCH, kwargs["run_id"]
        ),
    )
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        response = TestClient(app).post(
            "/v1/agents/run",
            headers={"Idempotency-Key": "same-client-key"},
            json={"agent": "default", "task": "hello"},
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert response.status_code == 200
    assert observed == {
        "tenant_id": "tenant-001",
        "user_id": "user-001",
        "key": "same-client-key",
    }
    expected = idempotency.principal_key(
        tenant_id="tenant-001", user_id="user-001", key="same-client-key"
    )
    assert conn.create_kwargs["idempotency_key"] == expected
    assert expected != "same-client-key"
    assert expected != idempotency.principal_key(
        tenant_id="tenant-001", user_id="different-user", key="same-client-key"
    )


def test_idempotency_lookup_failure_refuses_execution_instead_of_guessing(monkeypatch):
    from app.main import app

    conn = _FakeConn()

    def lookup(**kwargs):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr("app.agents.engine_delegate.idempotency.lookup_request", lookup)
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        response = TestClient(app).post(
            "/v1/agents/run",
            headers={"Idempotency-Key": "ambiguous"},
            json={"agent": "default", "task": "hello"},
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "IDEMPOTENCY_STATE_UNKNOWN"
    assert conn.create_kwargs is None


def test_idempotency_request_mismatch_refuses_execution_without_disclosing_prior_run(monkeypatch):
    from app.agents import idempotency
    from app.main import app

    conn = _FakeConn()
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.lookup_request",
        lambda **kwargs: idempotency.RequestLookup(idempotency.LookupStatus.MISMATCH),
    )
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        response = TestClient(app).post(
            "/v1/agents/run",
            headers={"Idempotency-Key": "reused-for-different-request"},
            json={"agent": "default", "task": "different effect"},
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "IDEMPOTENCY_REQUEST_MISMATCH"
    assert "run_id" not in response.text
    assert conn.create_kwargs is None


def test_idempotent_replay_runtime_failure_never_fabricates_queued_or_run_id(monkeypatch):
    from app.agents import idempotency
    from app.main import app

    class ReplayUnavailable(_FakeConn):
        async def get_run(self, run_id, **kwargs):
            raise AgentRuntimeError("runtime_unavailable", "runtime unavailable", 503)

    conn = ReplayUnavailable()
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.lookup_request",
        lambda **kwargs: idempotency.RequestLookup(
            idempotency.LookupStatus.MATCH, "other-user-secret-run"
        ),
    )
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        response = TestClient(app).post(
            "/v1/agents/run",
            headers={"Idempotency-Key": "ambiguous"},
            json={"agent": "default", "task": "hello"},
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "IDEMPOTENCY_REPLAY_UNKNOWN"
    assert "run_id" not in body
    assert "queued" not in response.text
    assert "other-user-secret-run" not in response.text
    assert conn.create_kwargs is None


def test_idempotency_commit_failure_reports_real_run_as_partial_unknown(monkeypatch):
    from app.agents import idempotency
    from app.main import app

    conn = _FakeConn()
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.lookup_request",
        lambda **kwargs: idempotency.RequestLookup(idempotency.LookupStatus.ABSENT),
    )
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.reserve_request",
        lambda **kwargs: idempotency.RequestLookup(
            idempotency.LookupStatus.RESERVED, reservation_token="reservation-token"
        ),
    )

    def record(**kwargs):
        raise RuntimeError("database unavailable after engine effect")

    monkeypatch.setattr("app.agents.engine_delegate.idempotency.finalize_request", record)
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        response = TestClient(app).post(
            "/v1/agents/run",
            headers={"Idempotency-Key": "commit-unknown"},
            json={"agent": "default", "task": "hello"},
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "IDEMPOTENCY_COMMIT_UNKNOWN"
    assert error["effect_state"] == "partial_unknown"
    assert error["run_id"] == "run-1"
    assert conn.create_kwargs is not None


def test_concurrent_idempotency_winner_does_not_hide_second_real_run(monkeypatch):
    from app.agents import idempotency
    from app.main import app

    conn = _FakeConn()
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.lookup_request",
        lambda **kwargs: idempotency.RequestLookup(idempotency.LookupStatus.ABSENT),
    )
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.reserve_request",
        lambda **kwargs: idempotency.RequestLookup(
            idempotency.LookupStatus.RESERVED, reservation_token="reservation-token"
        ),
    )
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.finalize_request",
        lambda **kwargs: idempotency.RequestLookup(idempotency.LookupStatus.MISMATCH),
    )
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        response = TestClient(app).post(
            "/v1/agents/run",
            headers={"Idempotency-Key": "racing-request"},
            json={"agent": "default", "task": "hello"},
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "IDEMPOTENCY_RACE_CONFLICT"
    assert error["effect_state"] == "partial_unknown"
    assert error["run_id"] == "run-1"
    assert "canonical_run_id" not in error


def test_pending_reservation_prevents_a_second_runtime_effect(monkeypatch):
    from app.agents import idempotency
    from app.main import app

    conn = _FakeConn()
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.lookup_request",
        lambda **kwargs: idempotency.RequestLookup(idempotency.LookupStatus.ABSENT),
    )
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.reserve_request",
        lambda **kwargs: idempotency.RequestLookup(idempotency.LookupStatus.PENDING),
    )
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        response = TestClient(app).post(
            "/v1/agents/run",
            headers={"Idempotency-Key": "already-reserved"},
            json={"agent": "default", "task": "same effect"},
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "IDEMPOTENCY_REQUEST_PENDING"
    assert error["effect_state"] == "pending_reconciliation"
    assert conn.create_kwargs is None


def test_runtime_success_without_valid_run_id_is_partial_unknown(monkeypatch):
    from app.main import app

    for payload in ({}, {"status": "queued"}, {"run_id": ""}, {"run_id": 42}):
        conn = _MalformedCreateConn(payload)
        monkeypatch.setattr(
            "app.agents.engine_delegate.get_runtime_connector", lambda conn=conn: conn
        )
        app.dependency_overrides[get_current_user] = lambda: principal()
        try:
            response = TestClient(app).post(
                "/v1/agents/run", json={"agent": "default", "task": "must have identity"}
            )
        finally:
            app.dependency_overrides.pop(get_current_user, None)

        assert response.status_code == 502
        error = response.json()["error"]
        assert error["code"] == "RUNTIME_CONTRACT_INVALID"
        assert error["effect_state"] == "partial_unknown"
        assert error["reconciliation_state"] == "runtime_state_unknown"


def test_malformed_runtime_success_preserves_idempotency_reservation_for_reconciliation(
    monkeypatch,
):
    from app.agents import idempotency
    from app.main import app

    conn = _MalformedCreateConn({"status": "queued"})
    audit_events = []
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    monkeypatch.setattr(
        "app.agents.engine_delegate._audit",
        lambda event, user, detail: audit_events.append(event),
    )
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.lookup_request",
        lambda **kwargs: idempotency.RequestLookup(idempotency.LookupStatus.ABSENT),
    )
    monkeypatch.setattr(
        "app.agents.engine_delegate.idempotency.reserve_request",
        lambda **kwargs: idempotency.RequestLookup(
            idempotency.LookupStatus.RESERVED, reservation_token="reservation-token"
        ),
    )
    app.dependency_overrides[get_current_user] = lambda: principal()
    try:
        response = TestClient(app).post(
            "/v1/agents/run",
            headers={"Idempotency-Key": "malformed-runtime"},
            json={"agent": "default", "task": "must reconcile"},
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "RUNTIME_CONTRACT_INVALID"
    assert error["effect_state"] == "partial_unknown"
    assert error["reconciliation_state"] == "pending_idempotency_reservation"
    assert "agent_run_created" not in audit_events
