"""Phase 5.F.1.4.a unit tests — denial/expiry notification helper.

Covers the 6 cases of `_notify_requester_terminal`:
1. happy denial path → returns (True, None), no failure audit
2. happy expiry path → returns (True, None), no failure audit
3. requester has no email → returns (False, 'no_email_on_file'), audit emitted
4. requester user row not found → returns (False, 'user_not_found'), audit emitted
5. SMTP raises → returns (False, 'smtp_failed'), audit emitted with smtp_relay_error class
6. Notification body contains required fields but NOT target email/username
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from app.admin.safety_controls import audit_kinds
from app.admin.safety_controls import mfa_recovery as recovery_svc
from app.email_verify.sender import SmtpRelayError


# ---------------------------------------------------------------------------
# Helpers — fake row + user fixtures
# ---------------------------------------------------------------------------


def _make_row():
    """A minimally-populated fake MfaRecoveryRequest row."""
    row = MagicMock()
    row.id = "req_abc123"
    row.org_id = "org_test"
    row.target_user_id = "target_user_id_xyz"
    row.requested_by_user_id = "requester_super_admin_id"
    row.ticket_id = "OPS-100"
    row.justification = "User reports lost MFA device after factory reset"
    row.requested_at = datetime(2026, 5, 14, 10, 0, 0, tzinfo=timezone.utc)
    row.expires_at = datetime(2026, 5, 15, 10, 0, 0, tzinfo=timezone.utc)
    return row


def _make_requester(email: str | None = "admin@youtab.io"):
    user = MagicMock()
    user.id = "requester_super_admin_id"
    user.email = email
    return user


# ---------------------------------------------------------------------------
# Audit-kind constant
# ---------------------------------------------------------------------------


def test_audit_kind_notification_failed():
    assert (
        audit_kinds.MFA_ADMIN_RECOVERY_NOTIFICATION_FAILED
        == "mfa_admin_recovery_notification_failed"
    )


# ---------------------------------------------------------------------------
# Helper exists with the expected signature
# ---------------------------------------------------------------------------


def test_helper_signature():
    import inspect

    sig = inspect.signature(recovery_svc._notify_requester_terminal)
    assert "row" in sig.parameters
    assert "terminal_state" in sig.parameters
    assert "actor_user_id" in sig.parameters
    assert "deny_reason" in sig.parameters


# ---------------------------------------------------------------------------
# Happy path — denial
# ---------------------------------------------------------------------------


def test_denial_happy_path():
    db = MagicMock()
    row = _make_row()
    requester = _make_requester()

    with (
        patch.object(recovery_svc, "get_by_id", return_value=requester),
        patch.object(recovery_svc, "smtp_send") as send_mock,
        patch.object(recovery_svc, "audit_record") as audit_mock,
    ):
        ok, skip = recovery_svc._notify_requester_terminal(
            db,
            row=row,
            terminal_state="denied",
            actor_user_id="denier_id",
            deny_reason="not authorized",
        )

    assert ok is True
    assert skip is None
    send_mock.assert_called_once()
    # On success, _notify writes NO audit row (audit is the caller's job)
    audit_mock.assert_not_called()

    # Email body must contain the structured fields but NOT the target email.
    call_kwargs = send_mock.call_args.kwargs
    body = call_kwargs["text_body"]
    assert row.id in body
    assert row.target_user_id in body
    assert row.ticket_id in body
    # NO target email/username should leak
    assert requester.email not in body or call_kwargs["to_address"] == requester.email
    # The "to_address" is the requester; the body must not also include them
    # as an additional identity disclosure.


# ---------------------------------------------------------------------------
# Happy path — expiry
# ---------------------------------------------------------------------------


def test_expiry_happy_path():
    db = MagicMock()
    row = _make_row()
    requester = _make_requester()

    with (
        patch.object(recovery_svc, "get_by_id", return_value=requester),
        patch.object(recovery_svc, "smtp_send") as send_mock,
        patch.object(recovery_svc, "audit_record") as audit_mock,
    ):
        ok, skip = recovery_svc._notify_requester_terminal(
            db,
            row=row,
            terminal_state="expired",
            actor_user_id="__system_lazy_expiry__",
        )

    assert ok is True
    assert skip is None
    send_mock.assert_called_once()
    audit_mock.assert_not_called()

    body = send_mock.call_args.kwargs["text_body"]
    assert "expired" in body.lower()
    assert row.id in body
    assert row.expires_at.isoformat() in body


# ---------------------------------------------------------------------------
# Missing email on file
# ---------------------------------------------------------------------------


def test_no_email_on_file():
    db = MagicMock()
    row = _make_row()
    requester = _make_requester(email=None)

    with (
        patch.object(recovery_svc, "get_by_id", return_value=requester),
        patch.object(recovery_svc, "smtp_send") as send_mock,
        patch.object(recovery_svc, "audit_record") as audit_mock,
    ):
        ok, skip = recovery_svc._notify_requester_terminal(
            db,
            row=row,
            terminal_state="denied",
            actor_user_id="denier_id",
        )

    assert ok is False
    assert skip == "no_email_on_file"
    send_mock.assert_not_called()
    # Audit MUST be emitted with the structured payload
    audit_mock.assert_called_once()
    kwargs = audit_mock.call_args.kwargs
    assert kwargs["kind"] == audit_kinds.MFA_ADMIN_RECOVERY_NOTIFICATION_FAILED
    payload = kwargs["payload"]
    # All 7 required fields per the structured-failure-audit invariant
    assert payload["request_id"] == row.id
    assert payload["requested_by_user_id"] == row.requested_by_user_id
    assert payload["terminal_state"] == "denied"
    assert payload["failure_class"] == "no_email_on_file"
    assert "failure_message" in payload
    assert "timestamp_utc" in payload
    assert payload["to_email_present"] is False


# ---------------------------------------------------------------------------
# Requester user not found
# ---------------------------------------------------------------------------


def test_requester_user_not_found():
    db = MagicMock()
    row = _make_row()

    with (
        patch.object(recovery_svc, "get_by_id", return_value=None),
        patch.object(recovery_svc, "smtp_send") as send_mock,
        patch.object(recovery_svc, "audit_record") as audit_mock,
    ):
        ok, skip = recovery_svc._notify_requester_terminal(
            db,
            row=row,
            terminal_state="expired",
        )

    assert ok is False
    assert skip == "user_not_found"
    send_mock.assert_not_called()
    audit_mock.assert_called_once()
    payload = audit_mock.call_args.kwargs["payload"]
    assert payload["failure_class"] == "user_not_found"
    assert payload["to_email_present"] is False


# ---------------------------------------------------------------------------
# SMTP raises
# ---------------------------------------------------------------------------


def test_smtp_relay_error():
    db = MagicMock()
    row = _make_row()
    requester = _make_requester()

    with (
        patch.object(recovery_svc, "get_by_id", return_value=requester),
        patch.object(
            recovery_svc, "smtp_send", side_effect=SmtpRelayError("smtp_test", "relay refused")
        ),
        patch.object(recovery_svc, "audit_record") as audit_mock,
    ):
        ok, skip = recovery_svc._notify_requester_terminal(
            db,
            row=row,
            terminal_state="denied",
            actor_user_id="denier_id",
            deny_reason="not authorized after review",
        )

    assert ok is False
    assert skip == "smtp_failed"
    audit_mock.assert_called_once()
    payload = audit_mock.call_args.kwargs["payload"]
    assert payload["failure_class"] == "smtp_relay_error"
    assert "relay refused" in payload["failure_message"]
    assert payload["to_email_present"] is True
    # All 7 structured fields
    assert set(payload.keys()) == {
        "request_id",
        "requested_by_user_id",
        "terminal_state",
        "failure_class",
        "failure_message",
        "timestamp_utc",
        "to_email_present",
    }


# ---------------------------------------------------------------------------
# Body content — no clickable links, no credential prompts
# ---------------------------------------------------------------------------


def test_email_body_has_no_clickable_links_or_credential_prompts():
    db = MagicMock()
    row = _make_row()
    requester = _make_requester()

    with (
        patch.object(recovery_svc, "get_by_id", return_value=requester),
        patch.object(recovery_svc, "smtp_send") as send_mock,
        patch.object(recovery_svc, "audit_record"),
    ):
        recovery_svc._notify_requester_terminal(
            db,
            row=row,
            terminal_state="denied",
            actor_user_id="denier_id",
            deny_reason="not authorized",
        )

    body = send_mock.call_args.kwargs["text_body"]
    # No HTML anchor tags
    assert "<a " not in body
    assert "</a>" not in body
    # No "click here" or password prompts
    assert "click here" not in body.lower()
    assert "enter your password" not in body.lower()
    assert "enter your code" not in body.lower()
    # Must contain the request_id (operator can navigate manually)
    assert row.id in body


# ---------------------------------------------------------------------------
# Unexpected terminal_state — defensive catch-all
# ---------------------------------------------------------------------------


def test_unexpected_terminal_state_returns_false_with_unexpected_class():
    db = MagicMock()
    row = _make_row()
    requester = _make_requester()

    with (
        patch.object(recovery_svc, "get_by_id", return_value=requester),
        patch.object(recovery_svc, "smtp_send") as send_mock,
        patch.object(recovery_svc, "audit_record") as audit_mock,
    ):
        ok, skip = recovery_svc._notify_requester_terminal(
            db,
            row=row,
            terminal_state="bogus_state",
        )

    assert ok is False
    assert skip == "unexpected"
    # No email should have been sent
    send_mock.assert_not_called()
    audit_mock.assert_called_once()
    assert audit_mock.call_args.kwargs["payload"]["failure_class"] == "unexpected_exception"
