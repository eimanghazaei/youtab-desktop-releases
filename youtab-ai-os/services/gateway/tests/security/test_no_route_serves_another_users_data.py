"""Nine routes served other people's data to anyone who asked. (OWASP A01)

The defect
----------
An AST sweep of all 216 route decorators in ``app/``, resolving each handler's
``Depends`` graph, found nine live routes with no authentication dependency of
any kind. They were not obscure: they were mounted, prefixed, and reachable.

  * ``GET  /v1/learning/agent-call-tasks``          — every task in the table:
    ``phone_number``, ``transcript``, ``recording_url``, ``report``. A third
    party's phone number and the verbatim content of a call, for every customer.
  * ``POST /v1/learning/agent-call-tasks/{id}/execute`` — execute any task by id,
    mutate four columns on it, read its transcript back.
  * ``GET  /v1/learning/feedback``                  — every feedback sample's
    ``prompt`` text, all customers.
  * ``GET  /v1/memory/{user_id}``                   — identity was a **path
    parameter**; naming a user returned their memory.
  * ``GET  /v1/support/tickets``                    — every ticket of every user.
  * ``POST /v1/support/tickets``                    — file a ticket **as**
    somebody else; the author came from the request body.
  * ``POST /v1/support/tickets/{id}/reply``         — reply **as** somebody else,
    on a ticket that was never even loaded.
  * ``POST /v1/support/tickets/{id}/status/{status}`` — set any ticket to any
    string.
  * the two ``/v1/learning/telephony/webhook/*`` routes — no signature, echoed
    whatever they were sent.

Two distinct failures are present, and they need different fixes. Six routes
simply had no gate. Three — ``POST /tickets``, ``POST /reply``, and
``GET /v1/memory/{user_id}`` — went further and took **identity from input**:
the client declared who it was and the server believed it. Adding a token check
alone would not have fixed those; the identity had to move to the session.

Why the scoping is by user and not by tenant
--------------------------------------------
Self-signup accounts are all created in the tenant ``_public``
(``app/auth/register_service.py``). A tenant-scoped filter on these routes would
pass for every pair of strangers and would look exactly like a fix while leaking
exactly as much. Every query below is therefore scoped by ``user_id``.

The guard
---------
``test_every_route_is_authenticated_or_deliberately_public`` walks the real
FastAPI dependency graph and fails on any route that is neither authenticated
nor in an explicit, justified allow-list. That is what makes this a fix for the
*class* rather than for nine instances: a tenth unauthenticated route cannot be
added without a reviewer writing its justification into PUBLIC_ROUTES.
"""

from __future__ import annotations

import pytest

# ===========================================================================
# Layer 1 — the class-level guard, over the real application
# ===========================================================================

AUTH_DEPENDENCY_NAMES = frozenset(
    {
        "get_current_user",
        "get_current_user_row",
        "get_inference_principal",
        "require_api_key",
        "require_role",
        "require_super_admin",
        "require_superadmin",
        "require_admin",
        "require_tenant_admin_or_above",
        "_any_authenticated",
        "_require_authenticated_writer",
        "_writer_dep",
        "_super_admin_dep",
        "_tenant_admin_dep",
    }
)

# Routes that are unauthenticated **on purpose**. Every entry needs a reason
# that survives being read aloud; "it has always been open" is not one.
PUBLIC_ROUTES: dict[tuple[str, str], str] = {
    # Bootstrap: you cannot hold a token before these succeed.
    ("POST", "/v1/auth/login"): "issues the token",
    ("POST", "/v1/auth/refresh"): "presents a refresh token, not an access token",
    ("POST", "/v1/auth/logout"): "must work with an already-invalid token",
    ("GET", "/v1/auth/password-policy"): "policy text shown on the signup form",
    ("POST", "/v1/auth/register"): "creates the account",
    ("POST", "/v1/auth/verify"): "proves the e-mail before an account exists",
    ("GET", "/v1/auth/oauth/google/authorize"): "starts the OAuth redirect",
    ("GET", "/v1/auth/oauth/google/callback"): "Google calls this, not the user",
    ("POST", "/v1/auth/oauth/complete"): "exchanges the OAuth code for a token",
    ("GET", "/auth/native/authorize"): (
        "validates S256 and loopback redirect, then starts Google OAuth without issuing tokens"
    ),
    ("POST", "/auth/native/token"): (
        "requires a one-use handoff code and matching PKCE verifier before issuing tokens"
    ),
    ("POST", "/auth/native/refresh"): (
        "requires a valid refresh token and rotates the existing authorized session"
    ),
    ("POST", "/v1/auth/password-reset/request"): "the user cannot log in — that is the point",
    ("POST", "/v1/auth/password-reset/confirm"): "same",
    ("POST", "/v1/email/otp/request"): "pre-authentication OTP",
    ("POST", "/v1/email/otp/verify"): "pre-authentication OTP",
    # Signature- or API-verified rather than token-verified.
    ("POST", "/v1/agent-call/wallet/webhook/mollie"): (
        "body is a hint; the payment is re-fetched from Mollie's API by id"
    ),
    ("POST", "/v1/subscriptions/webhook/mollie"): (
        "body is a hint; payment re-fetched from Mollie API by id before grant"
    ),
    ("POST", "/v1/voice/webhooks/twilio/twiml"): "Twilio HMAC signature",
    ("POST", "/v1/voice/webhooks/twilio/twiml/consent"): "Twilio HMAC signature",
    ("POST", "/v1/voice/webhooks/twilio/status"): "Twilio HMAC signature",
    ("POST", "/v1/voice/webhooks/twilio/recording"): "Twilio HMAC signature",
    ("POST", "/v1/voice/webhooks/twilio/incoming"): "Twilio HMAC signature",
    ("POST", "/v1/voice/webhooks/twilio/incoming/no-answer"): "Twilio HMAC signature",
    ("POST", "/v1/voice/webhooks/twilio/incoming/agent-ended"): "Twilio HMAC signature",
    ("POST", "/v1/learning/telephony/webhook/status"): "Twilio HMAC signature (added here)",
    ("POST", "/v1/learning/telephony/webhook/recording"): "Twilio HMAC signature (added here)",
    # Operational and static reads that carry no user data.
    ("GET", "/health"): "liveness probe",
    ("GET", "/ready"): "readiness probe (SCALE-02) — PII-free dependency health only, no user data",
    ("GET", "/v1/memory/health"): "liveness probe",
    ("GET", "/metrics"): "scrape endpoint",
    ("GET", "/v1/languages"): "static language list",
    ("GET", "/v1/learning/voices"): "static voice catalogue",
    ("GET", "/v1/plans/public"): "public price list",
    ("GET", "/v1/storefront/"): "public pricing; derived published prices only, no tenant data",
    (
        "GET",
        "/v1/storefront/{package_key}/quote",
    ): "checkout quote; server-derived, client names identity never amount",
    ("GET", "/v1/releases"): "public release notes",
}


def _auth_dependency_names(dependant) -> set[str]:
    """Every dependency callable reachable from this route, by name."""
    seen: set[str] = set()

    def walk(node) -> None:
        for sub in node.dependencies:
            call = getattr(sub, "call", None)
            name = getattr(call, "__name__", None)
            if name:
                seen.add(name)
            walk(sub)

    walk(dependant)
    return seen


def _api_routes() -> list[tuple[frozenset[str], str, object]]:
    """``(methods, full path, dependant)`` for every mounted route.

    Handles two different shapes on purpose. ``fastapi`` is unpinned in
    ``requirements.txt``, and newer versions no longer flatten an included
    router into ``app.routes`` — they keep it as one lazy ``_IncludedRouter``
    that expands on demand.

    That matters more than it looks. A walker that only understands ``APIRoute``
    finds **eight** routes on such a version instead of two hundred, and then
    every assertion below passes by having nothing to check. A guard that can
    quietly stop guarding is worse than no guard, because the green tick is
    still there.
    """
    from app.main import app
    from fastapi.routing import APIRoute

    out: list[tuple[frozenset[str], str, object]] = []

    def dependant_of(item):
        # On the lazy shape the context's own `dependant` is populated only once
        # the route has been matched; the underlying route always has it.
        return getattr(item, "dependant", None) or getattr(
            getattr(item, "original_route", None), "dependant", None
        )

    def visit(items) -> None:
        for item in items:
            if isinstance(item, APIRoute):
                out.append((frozenset(item.methods or ()), item.path, item.dependant))
            elif hasattr(item, "effective_candidates"):
                # Lazy include wrapper: expand it.
                visit(item.effective_candidates())
            elif hasattr(item, "methods") and hasattr(item, "path"):
                dep = dependant_of(item)
                if dep is None:
                    # Plain Starlette routes (/openapi.json, the docs) have no
                    # dependency graph and serve no user data.
                    continue
                out.append((frozenset(item.methods or ()), item.path, dep))

    visit(app.routes)
    assert len(out) > 100, (
        f"only {len(out)} routes were discovered; the walker is not seeing the "
        "application and every assertion below would pass vacuously"
    )
    return out


def test_every_route_is_authenticated_or_deliberately_public() -> None:
    """The guard. Before the fix this failed with nine routes listed."""
    offenders: list[str] = []
    for methods, path, dependant in _api_routes():
        if _auth_dependency_names(dependant) & AUTH_DEPENDENCY_NAMES:
            continue
        for method in sorted(methods - {"HEAD", "OPTIONS"}):
            if (method, path) in PUBLIC_ROUTES:
                continue
            offenders.append(f"{method} {path}")

    assert not offenders, (
        "these routes have no authentication dependency and no entry in "
        "PUBLIC_ROUTES:\n  " + "\n  ".join(sorted(offenders))
    )


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/v1/learning/agent-call-tasks"),
        ("POST", "/v1/learning/agent-call-tasks/{task_id}/execute"),
        ("GET", "/v1/learning/feedback"),
        ("GET", "/v1/memory/{user_id}"),
        ("GET", "/v1/support/tickets"),
        ("POST", "/v1/support/tickets"),
        ("POST", "/v1/support/tickets/{ticket_id}/reply"),
        ("POST", "/v1/support/tickets/{ticket_id}/status/{status}"),
    ],
)
def test_each_named_route_now_requires_a_caller(method: str, path: str) -> None:
    """Named individually so a failure says which one regressed.

    The parametrised list is the audit's finding list; the guard above is what
    catches the next one nobody has found yet.
    """
    matches = [d for methods, p, d in _api_routes() if p == path and method in methods]
    assert matches, f"{method} {path} is not mounted — did the path change?"
    for dependant in matches:
        assert (
            _auth_dependency_names(dependant) & AUTH_DEPENDENCY_NAMES
        ), f"{method} {path} still serves data without authenticating the caller"


def test_public_route_allowlist_has_no_stale_entries() -> None:
    """An allow-list that outlives its routes stops describing the system.

    Without this, deleting a public route leaves a permanent hole in the guard:
    the entry keeps matching nothing, and the next route added at that exact
    path inherits an exemption nobody chose for it.
    """
    live = {
        (method, path)
        for methods, path, _dependant in _api_routes()
        for method in methods - {"HEAD", "OPTIONS"}
    }
    stale = sorted(f"{m} {p}" for (m, p) in PUBLIC_ROUTES if (m, p) not in live)
    assert not stale, "PUBLIC_ROUTES names routes that no longer exist:\n  " + "\n  ".join(stale)


# ===========================================================================
# Layer 2 — identity comes from the session, never from the request body
# ===========================================================================


def test_create_ticket_ignores_a_user_id_supplied_by_the_client() -> None:
    """The impersonation half of the defect, asserted on the model itself.

    ``CreateTicketRequest.user_id`` is still accepted so existing callers keep
    working, so "the field is gone" is not the property to test — "the handler
    does not read it" is.
    """
    import inspect

    from app.support import routes as support_routes

    source = inspect.getsource(support_routes.create_ticket)
    assert "req.user_id" not in source, "the ticket author is still taken from the body"
    assert 'user["user_id"]' in source, "the ticket author must come from the session"


def test_reply_ignores_a_user_id_supplied_by_the_client() -> None:
    import inspect

    from app.support import routes as support_routes

    source = inspect.getsource(support_routes.reply_ticket)
    assert "req.user_id" not in source, "the reply author is still taken from the body"
    assert 'user["user_id"]' in source, "the reply author must come from the session"


def test_reply_loads_the_ticket_before_writing() -> None:
    """The old handler never read the ticket, so a reply could be attached to an
    id that did not exist and to a ticket belonging to anyone."""
    import inspect

    from app.support import routes as support_routes

    source = inspect.getsource(support_routes.reply_ticket)
    assert "_ticket_for(" in source, "the reply is still written without loading the ticket"


# ===========================================================================
# Layer 3 — the support helpers, as units
# ===========================================================================


def test_status_is_constrained_to_a_known_set() -> None:
    from app.support.routes import ALLOWED_TICKET_STATUSES

    assert "open" in ALLOWED_TICKET_STATUSES
    assert "closed" in ALLOWED_TICKET_STATUSES
    # The point of the set: a path segment can no longer become a column value.
    assert "deleted-by-me" not in ALLOWED_TICKET_STATUSES
    assert "" not in ALLOWED_TICKET_STATUSES


def test_only_named_roles_count_as_support_staff() -> None:
    from app.support.routes import _is_staff

    assert _is_staff({"role": "super_admin"}) is True
    assert _is_staff({"role": "user"}) is False
    assert _is_staff({"role": "admin"}) is False, "tenant admin is not Youtab support"
    assert _is_staff({}) is False, "a missing role must not be staff"
    assert _is_staff({"role": None}) is False


class _Ticket:
    def __init__(self, ticket_id: str, user_id: str) -> None:
        self.id = ticket_id
        self.user_id = user_id


class _FakeQuery:
    def __init__(self, result) -> None:
        self._result = result

    def filter(self, *_args, **_kwargs):
        return self

    def first(self):
        return self._result


class _FakeSession:
    def __init__(self, result) -> None:
        self._result = result

    def query(self, *_args, **_kwargs):
        return _FakeQuery(self._result)


def test_a_ticket_that_belongs_to_someone_else_is_not_found() -> None:
    """404 rather than 403, so the status code is not an id oracle."""
    from app.support.routes import _ticket_for
    from fastapi import HTTPException

    session = _FakeSession(_Ticket("t-1", "user-b"))
    with pytest.raises(HTTPException) as exc:
        _ticket_for(session, ticket_id="t-1", user={"user_id": "user-a", "role": "user"})
    assert exc.value.status_code == 404
    assert exc.value.detail == "ticket_not_found"


def test_a_missing_ticket_answers_exactly_like_someone_elses_ticket() -> None:
    """If the two answers differ, the difference is the leak."""
    from app.support.routes import _ticket_for
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as missing:
        _ticket_for(_FakeSession(None), ticket_id="t-1", user={"user_id": "user-a", "role": "user"})
    with pytest.raises(HTTPException) as foreign:
        _ticket_for(
            _FakeSession(_Ticket("t-1", "user-b")),
            ticket_id="t-1",
            user={"user_id": "user-a", "role": "user"},
        )
    assert missing.value.status_code == foreign.value.status_code
    assert missing.value.detail == foreign.value.detail


def test_the_owner_gets_their_own_ticket() -> None:
    from app.support.routes import _ticket_for

    ticket = _Ticket("t-1", "user-a")
    got = _ticket_for(
        _FakeSession(ticket), ticket_id="t-1", user={"user_id": "user-a", "role": "user"}
    )
    assert got is ticket


def test_support_staff_reach_a_ticket_that_is_not_theirs() -> None:
    """Support has to be able to answer the customer who wrote in."""
    from app.support.routes import _ticket_for

    ticket = _Ticket("t-1", "user-b")
    got = _ticket_for(
        _FakeSession(ticket),
        ticket_id="t-1",
        user={"user_id": "staff-1", "role": "super_admin"},
    )
    assert got is ticket


# ===========================================================================
# Layer 4 — the queries are scoped by user, not by tenant
# ===========================================================================


@pytest.mark.parametrize(
    "handler_name,module_path",
    [
        ("list_agent_call_tasks", "app.learning.routes"),
        ("execute_agent_call_task", "app.learning.routes"),
        ("list_feedback", "app.learning.routes"),
        ("list_tickets", "app.support.routes"),
    ],
)
def test_listing_handlers_filter_by_user_not_by_tenant(handler_name: str, module_path: str) -> None:
    """`_public` makes a tenant filter worthless here.

    Every self-signup account shares that tenant, so scoping these handlers by
    ``tenant_id`` would pass review, pass a tenant-isolation test, and still
    hand every customer every other customer's rows.
    """
    import importlib
    import inspect

    module = importlib.import_module(module_path)
    source = inspect.getsource(getattr(module, handler_name))
    assert 'user["user_id"]' in source, f"{handler_name} is not scoped to the caller"
    assert (
        ".all()" not in source or "filter(" in source
    ), f"{handler_name} still calls .all() without a filter"


def test_the_telephony_webhooks_verify_a_signature() -> None:
    """Kept rather than removed, per the Owner — so they must carry the anchor.

    Asserted against the *shared* verifier: a second HMAC implementation is the
    failure mode this is guarding, because the copy that drifts is the one
    nobody is reading.
    """
    import inspect

    from app.learning import routes as learning_routes

    for handler in (
        learning_routes.telephony_status_webhook,
        learning_routes.telephony_recording_webhook,
    ):
        source = inspect.getsource(handler)
        assert "verify_twilio_request" in source, f"{handler.__name__} verifies nothing"

    assert (
        learning_routes.verify_twilio_request.__module__ == "app.voice.webhooks"
    ), "the webhooks must use the single existing verifier, not a second copy"


def test_an_unsigned_webhook_is_refused_rather_than_echoed() -> None:
    from app.learning.routes import _signed_form_or_403
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        _signed_form_or_403(False, {"CallSid": "CA123"})
    assert exc.value.status_code == 403

    # And a verified request still passes through unchanged.
    assert _signed_form_or_403(True, {"CallSid": "CA123"}) == {"CallSid": "CA123"}


def test_memory_route_checks_the_path_id_against_the_session() -> None:
    """The path parameter is kept for compatibility but is no longer trusted."""
    import inspect

    from app import main

    source = inspect.getsource(main.get_memory)
    assert 'user["user_id"]' in source, "the memory route does not consult the session"
    assert "user_id != user" in source, "the path id is not checked against the caller"
