"""Unit tests for AgentRuntimeConnector (AR-PROD-01, Milestone 2).

Uses httpx.MockTransport to assert the connector's on-the-wire contract:
service bearer, forwarded identity headers, signed+nonce'd mutations whose
signature matches the engine's canonical string, version handshake, and the
error taxonomy. Async methods are driven via ``asyncio.run`` so no
pytest-asyncio plugin is required.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json

import httpx
import pytest
from app.agents.runtime_connector import AgentRuntimeConnector, AgentRuntimeError

SECRET = "y" * 50  # >= 43 chars
BASE = "http://engine.internal:8091"


def _mk(handler):
    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    return AgentRuntimeConnector(BASE, SECRET, client=client), client


def _expected_sig(method, path, tenant, user, body: bytes, ts, nonce, correlation):
    # Canonical signature v1 (8 fields) — mirrors the engine's
    # runtime_command_auth.canonical_string. Field 8 is the per-request
    # correlation id, so this oracle also proves the connector binds the SAME
    # correlation it puts on X-Youtab-Correlation-Id into the signature.
    canonical = "\n".join(
        [
            method.upper(),
            path,
            tenant,
            user,
            ts,
            nonce,
            hashlib.sha256(body).hexdigest(),
            correlation,
        ]
    )
    return hmac.new(SECRET.encode(), canonical.encode(), hashlib.sha256).hexdigest()


def test_reads_carry_service_bearer_and_identity_headers():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        seen["tenant"] = request.headers.get("x-youtab-tenant-id")
        seen["user"] = request.headers.get("x-youtab-user-id")
        seen["roles"] = request.headers.get("x-youtab-roles")
        seen["corr"] = request.headers.get("x-youtab-correlation-id")
        return httpx.Response(200, json={"agents": [{"id": "default"}], "runtime_available": True})

    conn, client = _mk(handler)
    try:
        out = asyncio.run(
            conn.list_agents(
                tenant_id="tenantA", user_id="userA", roles=["member"], correlation_id="cid-1"
            )
        )
    finally:
        asyncio.run(client.aclose())
    assert out["agents"][0]["id"] == "default"
    assert seen["auth"] == f"Bearer {SECRET}"
    assert seen["tenant"] == "tenantA"
    assert seen["user"] == "userA"
    assert seen["roles"] == "member"
    assert seen["corr"] == "cid-1"


def test_create_run_is_signed_and_signature_matches_engine_canonical():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = request.content
        captured["sig"] = request.headers.get("x-youtab-runtime-signature")
        captured["ts"] = request.headers.get("x-youtab-runtime-timestamp")
        captured["nonce"] = request.headers.get("x-youtab-runtime-nonce")
        captured["idem"] = request.headers.get("idempotency-key")
        captured["corr"] = request.headers.get("x-youtab-correlation-id")
        return httpx.Response(200, json={"run_id": "t_abc", "status": "queued"})

    conn, client = _mk(handler)
    try:
        out = asyncio.run(
            conn.create_run(
                tenant_id="tenantA",
                user_id="userA",
                roles=["member"],
                agent="default",
                task="add 2 and 2",
                idempotency_key="idem-1",
            )
        )
    finally:
        asyncio.run(client.aclose())
    assert out["run_id"] == "t_abc"
    # The signature the connector sent must verify under the engine's canonical
    # string over the EXACT wire bytes.
    # The connector mints its own correlation id when the caller passes none;
    # the oracle must bind that exact value (field 8), proving header==signature.
    assert captured["corr"] and captured["corr"].startswith("cid-")
    expected = _expected_sig(
        "POST",
        "/api/runtime/v1/runs",
        "tenantA",
        "userA",
        captured["body"],
        captured["ts"],
        captured["nonce"],
        captured["corr"],
    )
    assert captured["sig"] == expected
    assert captured["path"] == "/api/runtime/v1/runs"
    assert captured["idem"] == "idem-1"
    # body is compact JSON carrying the agent+task
    assert json.loads(captured["body"]) == {
        "agent": "default",
        "task": "add 2 and 2",
        "goal_mode": False,
    }


def test_each_mutation_uses_a_fresh_nonce():
    nonces = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonces.append(request.headers.get("x-youtab-runtime-nonce"))
        return httpx.Response(200, json={"run_id": "x", "status": "queued"})

    conn, client = _mk(handler)
    try:
        asyncio.run(conn.create_run(tenant_id="t", user_id="u", agent="default", task="a"))
        asyncio.run(conn.create_run(tenant_id="t", user_id="u", agent="default", task="b"))
    finally:
        asyncio.run(client.aclose())
    assert nonces[0] and nonces[1] and nonces[0] != nonces[1]


def test_handshake_rejects_incompatible_contract():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"contract_version": "999", "engine_version": "0.19.1"})

    conn, client = _mk(handler)
    try:
        with pytest.raises(AgentRuntimeError) as ei:
            asyncio.run(conn.handshake(tenant_id="t", user_id="u"))
    finally:
        asyncio.run(client.aclose())
    assert ei.value.code == "runtime_incompatible"


def test_handshake_accepts_matching_contract():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"contract_version": "1", "engine_version": "0.19.1"})

    conn, client = _mk(handler)
    try:
        caps = asyncio.run(conn.handshake(tenant_id="t", user_id="u"))
    finally:
        asyncio.run(client.aclose())
    assert caps["engine_version"] == "0.19.1"


@pytest.mark.parametrize(
    "engine_code,status,expected_code,expected_status",
    [
        ("run_not_found", 404, "run_not_found", 404),
        ("replayed", 409, "conflict", 409),
        ("agent_not_found", 404, "agent_not_found", 404),
        ("runtime_disabled", 503, "runtime_unavailable", 503),
        ("agent_and_task_required", 422, "invalid_request", 422),
    ],
)
def test_error_taxonomy_mapping(engine_code, status, expected_code, expected_status):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": engine_code})

    conn, client = _mk(handler)
    try:
        with pytest.raises(AgentRuntimeError) as ei:
            asyncio.run(conn.get_run("rid", tenant_id="t", user_id="u"))
    finally:
        asyncio.run(client.aclose())
    assert ei.value.code == expected_code
    assert ei.value.http_status == expected_status


def test_timeout_maps_to_timeout_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("slow")

    conn, client = _mk(handler)
    try:
        with pytest.raises(AgentRuntimeError) as ei:
            asyncio.run(conn.health(tenant_id="t", user_id="u"))
    finally:
        asyncio.run(client.aclose())
    assert ei.value.code == "timeout"
    assert ei.value.http_status == 504


def test_connection_error_maps_to_runtime_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    conn, client = _mk(handler)
    try:
        with pytest.raises(AgentRuntimeError) as ei:
            asyncio.run(conn.health(tenant_id="t", user_id="u"))
    finally:
        asyncio.run(client.aclose())
    assert ei.value.code == "runtime_unavailable"


def test_short_secret_is_refused_at_construction():
    with pytest.raises(ValueError):
        AgentRuntimeConnector(BASE, "short")


def test_host_header_override_is_sent_when_configured():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["host"] = request.headers.get("host")
        return httpx.Response(200, json={"agents": []})

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    conn = AgentRuntimeConnector(BASE, SECRET, host_header="127.0.0.1:8091", client=client)
    try:
        asyncio.run(conn.list_agents(tenant_id="t", user_id="u"))
    finally:
        asyncio.run(client.aclose())
    assert seen["host"] == "127.0.0.1:8091"


def test_no_host_override_uses_url_host():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["host"] = request.headers.get("host")
        return httpx.Response(200, json={"agents": []})

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    conn = AgentRuntimeConnector(BASE, SECRET, client=client)
    try:
        asyncio.run(conn.list_agents(tenant_id="t", user_id="u"))
    finally:
        asyncio.run(client.aclose())
    assert seen["host"] == "engine.internal:8091"


def test_events_cursor_params_forwarded():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["after"] = request.url.params.get("after")
        return httpx.Response(
            200, json={"events": [], "cursor": 7, "terminal": False, "status": "running"}
        )

    conn, client = _mk(handler)
    try:
        out = asyncio.run(conn.get_events("rid", tenant_id="t", user_id="u", after=7))
    finally:
        asyncio.run(client.aclose())
    assert seen["path"] == "/api/runtime/v1/runs/rid/events"
    assert seen["after"] == "7"
    assert out["cursor"] == 7


def test_engine_selection_config_errors_map_to_retryable_code():
    """ECO with no model tag (and unknown/unbound engines) return a 422 whose
    body code the connector must surface as ``engine_selection_unavailable`` so
    engine_delegate can fall through the Auto ladder instead of failing the run.
    """
    from app.agents.runtime_connector import AgentRuntimeError

    for engine_code in ("eco_model_unconfigured", "unknown_engine", "engine_unbound"):

        def handler(request: httpx.Request, _code=engine_code) -> httpx.Response:
            return httpx.Response(422, json={"error": _code})

        conn, client = _mk(handler)
        try:
            with pytest.raises(AgentRuntimeError) as ei:
                asyncio.run(
                    conn.create_run(
                        tenant_id="t",
                        user_id="u",
                        roles=["member"],
                        agent="default",
                        task="hi",
                        engine="eco.v01",
                    )
                )
        finally:
            asyncio.run(client.aclose())
        assert ei.value.code == "engine_selection_unavailable", engine_code
        assert ei.value.http_status == 409, engine_code


def test_unmapped_engine_422_still_reads_as_invalid_request():
    """A 422 whose body code we do NOT special-case stays a plain invalid_request
    (no accidental Auto fall-through on a genuine bad request)."""
    from app.agents.runtime_connector import AgentRuntimeError

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"error": "agent_and_task_required"})

    conn, client = _mk(handler)
    try:
        with pytest.raises(AgentRuntimeError) as ei:
            asyncio.run(
                conn.create_run(
                    tenant_id="t",
                    user_id="u",
                    roles=["member"],
                    agent="",
                    task="",
                    engine="x",
                )
            )
    finally:
        asyncio.run(client.aclose())
    assert ei.value.code == "invalid_request"


def test_runtime_segments_reject_paths_before_signing():
    import pytest
    from app.agents.runtime_connector import AgentRuntimeError, _runtime_segment

    assert _runtime_segment("run_01-abc") == "run_01-abc"
    for value in ("", "..", "a/b", "abc?x", "abc#x", "%2f", "a\n", None):
        with pytest.raises(AgentRuntimeError):
            _runtime_segment(value)
