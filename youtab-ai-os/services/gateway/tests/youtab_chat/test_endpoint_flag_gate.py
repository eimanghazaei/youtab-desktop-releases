"""Flag-gate smoke for the Layer-1 chat endpoint.

OWASP A05 — flag default off-by-default; flag check must run before
any persistence/dispatch work. Per PHASE_07_U_DESIGN §11.2 the gate
short-circuits with HTTP 503 ``youtab_chat/disabled``.
"""

from __future__ import annotations

import json


def _ct_minimal_payload() -> dict:
    """A minimal valid ChatMessageIn JSON body."""
    return {"schema_version": "1.0", "content": "ct_hello", "files": []}


def test_ct_endpoint_returns_503_when_flag_off(ct_test_client, ct_flag_off) -> None:
    """Flag OFF → 503 with ``type_slug: youtab_chat/disabled``."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == 503
    assert body["type"].endswith("/youtab_chat/disabled")


def test_ct_flag_off_response_carries_problem_json_media_type(ct_test_client, ct_flag_off) -> None:
    """RFC 7807 contract: media type is ``application/problem+json``."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    assert response.headers["content-type"].startswith("application/problem+json")


def test_ct_flag_off_payload_does_not_leak_tenant_id_or_internal_paths(
    ct_test_client, ct_flag_off
) -> None:
    """OWASP A09: the 503 detail must not echo tenant_id, URLs, or stack."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    detail = response.json().get("detail", "")
    assert "ct_tenant_layer1" not in detail
    assert "/v1/youtab_chat" not in detail
    assert "Traceback" not in detail


def test_ct_flag_on_does_not_short_circuit_503(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """Flag ON + mocks wired → endpoint proceeds past the gate (not 503).

    We don't fully assert success here (dispatch tests cover that);
    only that flag-on removes the gate's 503 short-circuit.
    """
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    assert response.status_code != 503
    # Either the SSE 200 path or some other non-gate problem; never a
    # ``youtab_chat/disabled`` document.
    if response.headers.get("content-type", "").startswith("application/problem+json"):
        body = response.json()
        assert not body.get("type", "").endswith("/youtab_chat/disabled")


def test_ct_unauthenticated_request_is_401(ct_flag_on) -> None:
    """No bearer token → 401 from ``get_current_user``; the gate never runs.

    Note: this fixture does NOT use ``ct_test_client`` because that
    overrides ``get_current_user`` to always succeed. Here we build a
    raw client to exercise the real bearer-token requirement.
    """
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    response = client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    assert response.status_code in (401, 403)


def test_ct_payload_with_bad_schema_version_is_422(ct_test_client, ct_flag_on) -> None:
    """Pydantic refuses schema_version != '1.0' at the boundary."""
    bad = {"schema_version": "2.0", "content": "ct_bad", "files": []}
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=bad,
    )
    assert response.status_code == 422
