"""Structural guard — no route may be added without authentication.

The security review found five separate holes with one shared cause: a
router was mounted in ``app/main.py`` and nobody noticed it carried no
auth dependency. ``/v1/orgs`` alone let an anonymous caller promote any
account to ``super_admin``. Reviewing each new route by eye is exactly
the control that already failed, so this test enforces it mechanically.

**How it works.** Every operation in the OpenAPI schema is driven with a
real anonymous request. Anything that does not answer 401/403 is
publicly reachable, and must appear in ``INTENTIONALLY_PUBLIC`` below
with a reason. Adding a new unauthenticated endpoint therefore fails CI
until someone states, in this file, why the public may call it.

Behaviour is asserted rather than introspected on purpose: it survives
FastAPI refactors (``_IncludedRouter`` nesting changed the shape of
``app.routes`` in 0.141) and it measures what an attacker actually
experiences, not what the decorator appears to promise.
"""

from __future__ import annotations

import re

import pytest
from app.main import app
from fastapi.testclient import TestClient

# 401 (no/!bad credentials) and 403 (authenticated but not allowed, or
# HTTPBearer refusing a missing header) both mean "the door is shut".
DENIED = {401, 403}

# Every operation the public is allowed to reach, each with the reason it
# is safe. Anything reachable and NOT listed here fails the test.
#
# Keep the reason honest and specific: "it is public" is not a reason.
INTENTIONALLY_PUBLIC: dict[tuple[str, str], str] = {
    # --- liveness / ops -----------------------------------------------------
    ("GET", "/health"): "Liveness probe. No data, used by Docker/uptime checks.",
    (
        "GET",
        "/ready",
    ): "Readiness probe (SCALE-02). PII-free dependency health only — DB/worker up/down booleans and exception type names, never user data — consumed by the orchestrator/load-balancer without app auth, exactly like /health.",
    (
        "GET",
        "/metrics",
    ): (
        "Prometheus scrape. Denied to the internet at the edge "
        "(infrastructure/nginx/nginx.conf) and can be token-gated with "
        "METRICS_TOKEN; Prometheus reaches it on the internal network."
    ),
    # --- credential flows: cannot require a session to obtain one -----------
    ("POST", "/v1/auth/login"): "Issues the session. Rate-limited, lockout after 5 failures.",
    ("POST", "/v1/auth/logout"): "Revokes a refresh token supplied in the body.",
    ("POST", "/v1/auth/refresh"): "Exchanges a refresh token; the token IS the credential.",
    ("POST", "/v1/auth/register"): "Self-signup. Creates a viewer only, email-verified.",
    ("POST", "/v1/auth/verify"): "Completes email verification from a mailed code.",
    ("POST", "/v1/auth/password-reset/request"): "Recovery for a user who cannot log in.",
    (
        "POST",
        "/v1/auth/password-reset/confirm",
    ): "Recovery. One guess per issued code (see password_reset_service).",
    ("GET", "/v1/auth/password-policy"): "Rules the signup form renders. No user data.",
    ("POST", "/v1/auth/oauth/complete"): "OAuth handoff; the signed state is the credential.",
    ("GET", "/v1/auth/oauth/google/authorize"): "Starts the Google OAuth redirect.",
    ("GET", "/v1/auth/oauth/google/callback"): "Google redirects the browser here.",
    ("GET", "/auth/native/authorize"): (
        "Public native OAuth bootstrap: validates S256, loopback callback and state; "
        "sets an HttpOnly OAuth cookie and redirects to Google without issuing tokens."
    ),
    ("POST", "/auth/native/token"): (
        "Exchanges a short-lived, single-use handoff only with its matching PKCE verifier; "
        "validates the session and workspace before returning credentials."
    ),
    ("POST", "/auth/native/refresh"): (
        "Requires an unrevoked refresh token; existing session rotation and user/workspace "
        "checks precede issuance of replacement credentials."
    ),
    ("POST", "/v1/email/otp/request"): (
        "Pre-session email verification. Capped per RECIPIENT "
        "(60s gap, 5/hour) so it cannot be aimed at a victim's inbox."
    ),
    ("POST", "/v1/email/otp/verify"): "Consumes the mailed code; attempts capped at 5.",
    # --- provider callbacks: signed or verified, never trusted --------------
    ("POST", "/v1/agent-call/wallet/webhook/mollie"): (
        "Mollie sends no signature by design. The body is treated as a hint "
        "only — the handler re-fetches authoritative state from the Mollie "
        "API over an authenticated connection before any money moves."
    ),
    ("POST", "/v1/subscriptions/webhook/mollie"): (
        "Mollie sends no signature by design. The body is a hint; the handler "
        "re-fetches authoritative payment state from the Mollie API by id and "
        "only then grants the subscription."
    ),
    # --- static catalogues: no tenant data ----------------------------------
    ("GET", "/v1/languages"): "Static list of supported language codes.",
    ("GET", "/v1/learning/voices"): "Static TTS voice catalogue.",
    ("GET", "/v1/plans/public"): "Pricing page content. Marketing-safe fields only.",
    ("GET", "/v1/storefront/"): (
        "Public pricing page. Derived published prices only; no tenant data or internal ids."
    ),
    ("GET", "/v1/storefront/{package_key}/quote"): (
        "Checkout quote. Server-derived from the published version; the client names an identity, never an amount."
    ),
}


def _probe_targets() -> list[tuple[str, str]]:
    """(METHOD, path) for every documented operation."""
    targets: list[tuple[str, str]] = []
    for path, operations in app.openapi().get("paths", {}).items():
        for method in operations:
            if method.lower() in ("get", "post", "put", "patch", "delete"):
                targets.append((method.upper(), path))
    return sorted(targets)


@pytest.fixture
def anon_client(monkeypatch):
    """Anonymous client with the IP rate limiter neutralised.

    Without this the sweep trips the 60-req/min limiter and every later
    route answers 429 — which is neither 401 nor 403, so the test would
    report the whole API as publicly reachable. A false RED is less
    dangerous than a false green but still useless.
    """
    import app.security.rate_limit as rate_limit

    monkeypatch.setattr(rate_limit, "RATE_LIMIT", 10**9)
    app.dependency_overrides.clear()
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.dependency_overrides.clear()


def _reachable_anonymously(client: TestClient) -> set[tuple[str, str]]:
    reachable: set[tuple[str, str]] = set()
    for method, path in _probe_targets():
        url = re.sub(r"\{[^}]+\}", "probe", path)
        body = {} if method in ("POST", "PUT", "PATCH") else None
        try:
            status = client.request(method, url, json=body).status_code
        except Exception:
            # A route that explodes on a hostile anonymous call is still a
            # route that ran without credentials — count it as reachable.
            status = 500
        if status not in DENIED:
            reachable.add((method, path))
    return reachable


def test_the_sweep_actually_covers_the_api(anon_client):
    """Anti-false-green: prove the probe sees a real, populated API.

    If the enumeration silently returned nothing (an OpenAPI shape change,
    an import failure), every assertion below would pass vacuously and the
    guard would report an all-clear it never checked.
    """
    targets = _probe_targets()
    assert len(targets) > 150, f"only {len(targets)} operations discovered — enumeration broke"
    assert ("POST", "/v1/auth/login") in targets, "known public route missing from the sweep"
    assert ("GET", "/v1/orgs") in targets, "known protected route missing from the sweep"


def test_no_route_is_reachable_without_authentication(anon_client):
    """The guard. A new unauthenticated route fails here, by design."""
    unexpected = sorted(_reachable_anonymously(anon_client) - set(INTENTIONALLY_PUBLIC))

    assert not unexpected, (
        "\n\nThese endpoints answered an ANONYMOUS request without 401/403:\n\n"
        + "\n".join(f"    {m} {p}" for m, p in unexpected)
        + "\n\nEvery route must require authentication unless the public "
        "genuinely needs it. This is the exact defect class that let an "
        "anonymous caller promote themselves to super_admin via /v1/orgs.\n\n"
        "Fix it one of two ways:\n"
        "  1. Add auth — `user=Depends(get_current_user)` on the route, or\n"
        "     `dependencies=[Depends(require_super_admin())]` on the router,\n"
        "     and scope every query by the caller's org_id/user_id; or\n"
        "  2. If the public MUST reach it, add it to INTENTIONALLY_PUBLIC in\n"
        "     this file with a reason that would satisfy a security reviewer.\n"
    )


def test_the_public_allowlist_has_no_stale_entries(anon_client):
    """Keep the list truthful: an entry that is now protected must go.

    A stale allowlist quietly grants future permission to reopen a route
    that somebody deliberately closed.
    """
    reachable = _reachable_anonymously(anon_client)
    stale = sorted(set(INTENTIONALLY_PUBLIC) - reachable)

    assert not stale, (
        "\n\nThese are listed as intentionally public but now require auth:\n\n"
        + "\n".join(f"    {m} {p}" for m, p in stale)
        + "\n\nRemove them from INTENTIONALLY_PUBLIC — leaving them there "
        "pre-authorises reopening a route that was closed on purpose.\n"
    )


def test_every_public_route_states_a_reason():
    """An allowlist without reasons decays into a list of exceptions."""
    for key, reason in INTENTIONALLY_PUBLIC.items():
        assert len(reason.strip()) >= 25, f"{key} needs a real justification, got {reason!r}"
