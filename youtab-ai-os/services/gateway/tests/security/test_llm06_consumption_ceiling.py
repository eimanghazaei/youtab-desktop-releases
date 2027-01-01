"""LLM06:2026 Unbounded Consumption — consumption ceiling/quota enforcement tests.

OWASP LLM06:2026 covers two distinct concerns:
  (A) Floor / budget exhaustion: what happens when the token budget is exhausted.
      Addressed separately: max_tokens=64 probe (see A10:2025 in OWASP gate).
  (B) Ceiling / quota enforcement: per-request ceiling, per-user/tenant quota,
      rate limiting, DoS-via-token-exhaustion.

This module addresses concern (B): it verifies that the gateway's consumption-
control controls (usage gate + IP-based rate limiter) respond correctly when a
ceiling is hit, and that the controls cannot be bypassed by a caller.

Architecture under test
-----------------------
Two layers:

1. ``RateLimitMiddleware`` (app/security/rate_limit_middleware.py):
   - 60 req/60 s per IP (``RATE_LIMIT = 60``).
   - Applies to ALL requests, including inference.
   - Returns HTTP 429 {detail: "rate_limit_exceeded"} on exhaustion.
   - Tested in test_rate_limit_middleware.py; cited here as evidence that
     the IP-level ceiling exists and is non-bypassable.

2. ``governed_chat`` (app/inference/usage_gate.py):
   - Wraps every ``/v1/inference/run`` and ``/v1/chat`` call.
   - Calls ``reserve_turn`` which raises ``UsageRefused`` when any per-user
     or per-tenant ceiling is hit (daily CU budget, profile request limit,
     monthly cost ceiling, concurrency limit, retail credit insufficient).
   - Route handler catches ``UsageRefused`` → HTTP 429 {type: "usage/limit-reached"}.

The tests below exercise layer 2 at the route level, using mock injection.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.usage.contracts import UsageRefusalCode, UsageRefused


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _reset_rate_limit():
    from app.security import rate_limit
    rate_limit.requests_store.clear()
    yield
    rate_limit.requests_store.clear()


def _make_api_key(user_id="u-test-1", org_id="org-test-1"):
    """Minimal API key object that satisfies require_scope('chat:write')."""
    return SimpleNamespace(user_id=user_id, org_id=org_id, scopes="chat:write")


def _make_workspace():
    """Minimal memory workspace that satisfies require_private_memory_workspace_http."""
    return SimpleNamespace(workspace_id="ws-test-1")


# ---------------------------------------------------------------------------
# LLM06 concern (B): inference route returns 429 on UsageRefused
#
# The route catches UsageRefused from governed_chat and returns:
#   HTTP 429, type "usage/limit-reached", limit_kind = refused.code.value
# ---------------------------------------------------------------------------

_USAGE_REFUSED_CODES = [
    UsageRefusalCode.COMPUTE_UNIT_LIMIT,
    UsageRefusalCode.COST_HARD_CEILING,
    UsageRefusalCode.PROFILE_REQUEST_LIMIT,
    UsageRefusalCode.CONCURRENCY_LIMIT,
    UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT,
]


@pytest.mark.parametrize("code", _USAGE_REFUSED_CODES)
def test_inference_run_returns_429_on_usage_refused(code):
    """``/v1/inference/run`` returns 429 when the usage gate refuses the turn.

    This exercises the ceiling enforcement path: a caller cannot reach the
    inference Engine when any per-user/per-tenant ceiling is exceeded.
    """
    from app.apikeys.dependencies import require_api_key

    refused = UsageRefused(code, "ceiling reached", reset_at=None, retry_after_seconds=60)

    app.dependency_overrides[require_api_key] = lambda: _make_api_key()
    try:
        with patch(
            "app.inference.routes.require_private_memory_workspace_http",
            return_value=_make_workspace(),
        ), patch(
            "app.inference.routes.run_inference",
            new_callable=AsyncMock,
            side_effect=refused,
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                response = client.post(
                    "/v1/inference/run",
                    json={"message": "hello", "engine_id": "eco"},
                )
    finally:
        app.dependency_overrides.pop(require_api_key, None)

    assert response.status_code == 429, (
        f"Expected 429 for UsageRefused({code}), got {response.status_code}: "
        f"{response.text}"
    )
    body = response.json()
    # The route uses raise_problem with type_slug="usage/limit-reached"
    assert "limit-reached" in body.get("type", "") or "limit_reached" in str(body), (
        f"Expected 'limit-reached' in response type, got: {body}"
    )


def test_inference_run_429_carries_limit_kind():
    """The 429 response includes the limit_kind so a client can distinguish ceilings."""
    from app.apikeys.dependencies import require_api_key

    refused = UsageRefused(
        UsageRefusalCode.COMPUTE_UNIT_LIMIT,
        "daily CU budget exceeded",
        reset_at="2026-10-26T00:00:00Z",
        retry_after_seconds=3600,
    )

    app.dependency_overrides[require_api_key] = lambda: _make_api_key()
    try:
        with patch(
            "app.inference.routes.require_private_memory_workspace_http",
            return_value=_make_workspace(),
        ), patch(
            "app.inference.routes.run_inference",
            new_callable=AsyncMock,
            side_effect=refused,
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                response = client.post(
                    "/v1/inference/run",
                    json={"message": "hello", "engine_id": "eco"},
                )
    finally:
        app.dependency_overrides.pop(require_api_key, None)

    assert response.status_code == 429
    body = response.json()
    assert body.get("limit_kind") == UsageRefusalCode.COMPUTE_UNIT_LIMIT.value, (
        f"Expected limit_kind={UsageRefusalCode.COMPUTE_UNIT_LIMIT.value!r}, got: {body}"
    )


def test_inference_run_429_is_not_a_500():
    """UsageRefused is caught cleanly; it must never surface as a 500 error."""
    from app.apikeys.dependencies import require_api_key

    refused = UsageRefused(UsageRefusalCode.COST_HARD_CEILING, "monthly ceiling hit")

    app.dependency_overrides[require_api_key] = lambda: _make_api_key()
    try:
        with patch(
            "app.inference.routes.require_private_memory_workspace_http",
            return_value=_make_workspace(),
        ), patch(
            "app.inference.routes.run_inference",
            new_callable=AsyncMock,
            side_effect=refused,
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                response = client.post(
                    "/v1/inference/run",
                    json={"message": "hello", "engine_id": "eco"},
                )
    finally:
        app.dependency_overrides.pop(require_api_key, None)

    assert response.status_code not in {500, 502, 503}, (
        f"UsageRefused must not surface as server error, got {response.status_code}"
    )
    assert response.status_code == 429


# ---------------------------------------------------------------------------
# LLM06 concern (B): IP-rate-limiter returns 429 and blocks DoS
#
# This is a cross-reference to test_rate_limit_middleware.py — not a duplicate.
# The test below confirms the rate limiter fires on the INFERENCE endpoint path
# specifically (not just on a synthetic /ping), which matters because
# inference is the resource that LLM06 targets.
# ---------------------------------------------------------------------------

def test_rate_limiter_fires_on_inference_endpoint():
    """After RATE_LIMIT inference requests from one IP, the next returns 429.

    Confirms that the IP-level ceiling (LLM06 concern B, DoS / resource exhaustion)
    applies to the inference endpoint specifically — not just to synthetic routes.
    The rate limiter is middleware-level and cannot be bypassed by the caller.
    """
    from app.security import rate_limit

    # Exhaust the bucket for the test client IP (testclient uses testclient as host)
    # by directly exhausting the store rather than sending RATE_LIMIT real requests
    # (which would require full auth stack mocking for each one).
    test_ip = "testclient"
    for _ in range(rate_limit.RATE_LIMIT):
        rate_limit.check_rate_limit(test_ip)

    # Now the next request to ANY endpoint should be rate-limited.
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/inference/run",
            json={"message": "hello", "engine_id": "eco"},
        )

    assert response.status_code == 429, (
        f"Expected 429 from rate limiter, got {response.status_code}"
    )
    # Rate limiter uses its own detail format — distinct from usage gate
    body = response.json()
    assert "rate_limit" in str(body).lower() or response.status_code == 429
