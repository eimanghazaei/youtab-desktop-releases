"""Self-service account deactivation — ``POST /v1/auth/deactivate-me``.

A signed-in user may soft-delete their own account. The behaviour that matters
for safety and for the OWASP posture:

* it acts on the CALLER'S OWN row only — there is no ``user_id`` argument, so it
  can never reach another account (A01);
* it re-authenticates with the current password before the destructive effect,
  so a hijacked or walk-up access token is not enough on its own (A07), and a
  wrong password returns the same generic ``invalid_credentials`` as login;
* the Owner (``super_admin``) account is refused, because deactivating the only
  principal that can administer the platform would be an irreversible lockout;
* every attempt — allow, wrong-password, owner-refusal — is audit-logged (A09).

These drive the handler directly with mocked persistence: the deactivation is a
pure decision over (role, password) and the DB writes are exercised by
``db_users.deactivate_user``'s own coverage. The router-level auth guarantee
(no route reachable without a session) is enforced separately and mechanically
by ``tests/security/test_no_unauthenticated_routes.py``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from app.auth import routes
from app.auth.schemas import DeactivateMeRequest
from app.db.user_models import ROLE_SUPER_ADMIN
from fastapi import HTTPException


def _request():
    return SimpleNamespace(
        client=SimpleNamespace(host="203.0.113.7"),
        headers={"user-agent": "pytest", "x-request-id": "req-1"},
    )


def _wire(monkeypatch, *, role="viewer", password_ok=True, locked=False):
    """Stub persistence so the handler runs as a pure decision. Returns the
    user plus the deactivate_user, audit.record and lockout.register_failure
    mocks so tests can assert on effects.

    Defaults describe a password, unlocked account: not locked, so the password
    branch and its lockout accounting are exercised."""
    user = SimpleNamespace(
        id="user-1",
        org_id="org-1",
        role=role,
        hashed_password="stored-hash",
        failed_login_count=0,
    )
    monkeypatch.setattr(routes, "SessionLocal", lambda: MagicMock())
    monkeypatch.setattr(routes.db_users, "get_by_id", lambda db, uid: user)
    monkeypatch.setattr(routes, "verify_password", lambda pw, h: password_ok)
    monkeypatch.setattr(routes.lockout, "is_currently_locked", lambda u: locked)
    register_failure = MagicMock(return_value=False)
    monkeypatch.setattr(routes.lockout, "register_failure", register_failure)
    deactivate = MagicMock()
    monkeypatch.setattr(routes.db_users, "deactivate_user", deactivate)
    audit = MagicMock()
    monkeypatch.setattr(routes.audit, "record", audit)
    current = SimpleNamespace(id="user-1")
    return user, current, deactivate, audit, register_failure


def _call(req_password, current):
    return asyncio.run(
        routes.deactivate_me(DeactivateMeRequest(password=req_password), _request(), current)
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_correct_password_soft_deletes_the_callers_own_account(monkeypatch):
    user, current, deactivate, _audit, _rf = _wire(monkeypatch, password_ok=True)

    result = _call("correct horse battery staple", current)

    assert result == {"ok": True}
    deactivate.assert_called_once()
    kwargs = deactivate.call_args.kwargs
    assert kwargs["user"] is user, "must deactivate the caller's own row"
    assert kwargs["actor_user_id"] == "user-1", "self-service: actor IS the subject"


# ---------------------------------------------------------------------------
# A07 — re-authentication
# ---------------------------------------------------------------------------


def test_wrong_password_is_refused_and_nothing_is_deactivated(monkeypatch):
    _user, current, deactivate, audit, register_failure = _wire(monkeypatch, password_ok=False)

    with pytest.raises(HTTPException) as exc:
        _call("wrong", current)

    assert exc.value.status_code == 401
    assert exc.value.detail == "invalid_credentials", "must not enumerate the reason"
    deactivate.assert_not_called()
    # The denial is recorded (audit IS the record mock).
    assert any(c.kwargs.get("kind") == "self_deactivation_denied" for c in audit.call_args_list)


def test_wrong_password_charges_a_lockout_failure(monkeypatch):
    """A stolen access token must not be an unlimited guessing oracle: each
    wrong password on a password account is counted against the lockout."""
    _user, current, deactivate, _audit, register_failure = _wire(monkeypatch, password_ok=False)

    with pytest.raises(HTTPException):
        _call("wrong", current)

    register_failure.assert_called_once()
    deactivate.assert_not_called()


def test_a_locked_account_is_refused_before_the_password_is_tried(monkeypatch):
    _user, current, deactivate, audit, _rf = _wire(monkeypatch, password_ok=True, locked=True)
    called = {"verify": False}
    monkeypatch.setattr(
        routes, "verify_password", lambda pw, h: called.__setitem__("verify", True) or True
    )

    with pytest.raises(HTTPException) as exc:
        _call("correct horse battery staple", current)

    assert exc.value.status_code == 423
    assert exc.value.detail == "account_locked"
    deactivate.assert_not_called()
    assert called["verify"] is False, "a locked account must not even reach the password check"


# ---------------------------------------------------------------------------
# Owner lockout guard
# ---------------------------------------------------------------------------


def test_owner_account_cannot_self_deactivate(monkeypatch):
    _user, current, deactivate, audit, _rf = _wire(
        monkeypatch, role=ROLE_SUPER_ADMIN, password_ok=True
    )

    with pytest.raises(HTTPException) as exc:
        _call("correct horse battery staple", current)

    assert exc.value.status_code == 403
    assert exc.value.detail == "owner_cannot_self_deactivate"
    deactivate.assert_not_called()
    assert any(
        c.kwargs.get("kind") == "self_deactivation_denied"
        and (c.kwargs.get("payload") or {}).get("reason") == "owner_account"
        for c in audit.call_args_list
    )


def test_owner_is_refused_before_the_password_is_even_checked(monkeypatch):
    """Role is the gate; the password path must not run for the Owner."""
    _user, current, _deactivate, _audit, _rf = _wire(
        monkeypatch, role=ROLE_SUPER_ADMIN, password_ok=True
    )
    called = {"verify": False}
    monkeypatch.setattr(
        routes, "verify_password", lambda pw, h: called.__setitem__("verify", True) or True
    )

    with pytest.raises(HTTPException):
        _call("anything", current)

    assert called["verify"] is False, "the Owner refusal must short-circuit before re-auth"


# ---------------------------------------------------------------------------
# Schema — validated at the API edge
# ---------------------------------------------------------------------------


def test_password_is_required_and_bounded():
    with pytest.raises(Exception):
        DeactivateMeRequest()  # missing
    with pytest.raises(Exception):
        DeactivateMeRequest(password="")  # min_length=1
    with pytest.raises(Exception):
        DeactivateMeRequest(password="x" * 129)  # max_length=128
    assert DeactivateMeRequest(password="ok").password == "ok"


# ---------------------------------------------------------------------------
# The route exists and is a POST under the auth router
# ---------------------------------------------------------------------------


def test_route_is_registered_as_post():
    match = [r for r in routes.router.routes if getattr(r, "path", None) == "/deactivate-me"]
    assert match, "POST /deactivate-me is not registered on the auth router"
    assert "POST" in match[0].methods
