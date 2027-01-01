"""Phase 5.F.1.2 unit tests — admin_force_disable + mfa_recovery orchestration.

Covers the service-layer primitive and the orchestration layer's
rejection paths. The end-to-end happy path with real DB writes is
exercised by ``scripts/ops/test_admin_mfa_recovery_5f12.sh`` at
deploy time.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from app.admin.safety_controls import audit_kinds
from app.admin.safety_controls import mfa_recovery as recovery_svc
from app.admin.safety_controls.schemas import MfaRecoveryRequest

# ---------------------------------------------------------------------------
# Pydantic schema validation
# ---------------------------------------------------------------------------


def test_request_rejects_short_justification():
    with pytest.raises(Exception):
        MfaRecoveryRequest(justification="too short", ticket_id="OPS-1")


def test_request_rejects_empty_ticket():
    with pytest.raises(Exception):
        MfaRecoveryRequest(
            justification="this is a long enough justification",
            ticket_id="",
        )


def test_request_accepts_valid_input():
    body = MfaRecoveryRequest(
        justification="User reports lost MFA device after factory reset",
        ticket_id="OPS-1234",
    )
    assert body.skip_email_notification is False
    assert body.ticket_id == "OPS-1234"


# ---------------------------------------------------------------------------
# Audit kind constants
# ---------------------------------------------------------------------------


def test_audit_kinds_values():
    assert audit_kinds.MFA_ADMIN_RECOVERED == "mfa_admin_recovered"
    assert audit_kinds.MFA_ADMIN_RECOVERY_RATE_LIMITED == "mfa_admin_recovery_rate_limited"
    assert audit_kinds.MFA_ADMIN_RECOVERY_EMAIL_FAILED == "mfa_admin_recovery_email_failed"
    assert audit_kinds.MFA_ADMIN_RECOVERY_STEP_UP_MISSING == "mfa_admin_recovery_step_up_missing"


# ---------------------------------------------------------------------------
# Quota helpers
# ---------------------------------------------------------------------------


def test_hourly_cap_default():
    import os

    old = os.environ.pop("MFA_ADMIN_RECOVERY_HOURLY_CAP", None)
    try:
        assert recovery_svc._hourly_cap() == 3
    finally:
        if old is not None:
            os.environ["MFA_ADMIN_RECOVERY_HOURLY_CAP"] = old


def test_hourly_cap_env_override(monkeypatch):
    monkeypatch.setenv("MFA_ADMIN_RECOVERY_HOURLY_CAP", "10")
    assert recovery_svc._hourly_cap() == 10


def test_hourly_cap_bad_env_falls_back(monkeypatch):
    monkeypatch.setenv("MFA_ADMIN_RECOVERY_HOURLY_CAP", "not-an-int")
    assert recovery_svc._hourly_cap() == 3


def test_daily_cap_default():
    import os

    old = os.environ.pop("MFA_ADMIN_RECOVERY_DAILY_CAP", None)
    try:
        assert recovery_svc._daily_cap() == 20
    finally:
        if old is not None:
            os.environ["MFA_ADMIN_RECOVERY_DAILY_CAP"] = old


def test_step_up_scope_constant():
    assert recovery_svc.STEP_UP_SCOPE == "mfa_recovery"


# ---------------------------------------------------------------------------
# RateLimited exception shape
# ---------------------------------------------------------------------------


def test_rate_limited_carries_window_cap_observed():
    exc = recovery_svc.RateLimited(window="hourly", cap=3, observed=4)
    assert exc.window == "hourly"
    assert exc.cap == 3
    assert exc.observed == 4
    assert "hourly" in str(exc)
    assert "cap=3" in str(exc)


# ---------------------------------------------------------------------------
# Rate-limit enforcement — mocked DB
# ---------------------------------------------------------------------------


def test_enforce_rate_limit_allows_under_cap(monkeypatch):
    db = MagicMock()
    monkeypatch.setenv("MFA_ADMIN_RECOVERY_HOURLY_CAP", "3")
    monkeypatch.setenv("MFA_ADMIN_RECOVERY_DAILY_CAP", "20")
    with patch.object(recovery_svc, "_count_recent_requests", return_value=0):
        recovery_svc._enforce_rate_limit(db, actor_user_id="super_admin_id")


def test_enforce_rate_limit_blocks_at_hourly_cap(monkeypatch):
    db = MagicMock()
    monkeypatch.setenv("MFA_ADMIN_RECOVERY_HOURLY_CAP", "3")
    with patch.object(recovery_svc, "_count_recent_requests", return_value=3):
        with pytest.raises(recovery_svc.RateLimited) as exc_info:
            recovery_svc._enforce_rate_limit(db, actor_user_id="super_admin_id")
        assert exc_info.value.window == "hourly"
        assert exc_info.value.cap == 3


def test_enforce_rate_limit_blocks_at_daily_cap(monkeypatch):
    """Hourly count is 0 (allowed) but daily is at cap → daily blocks."""
    db = MagicMock()
    monkeypatch.setenv("MFA_ADMIN_RECOVERY_HOURLY_CAP", "3")
    monkeypatch.setenv("MFA_ADMIN_RECOVERY_DAILY_CAP", "20")
    call_count = {"n": 0}

    def fake_count(db, *, actor_user_id, window_seconds):
        call_count["n"] += 1
        return 0 if call_count["n"] == 1 else 20

    with patch.object(recovery_svc, "_count_recent_requests", side_effect=fake_count):
        with pytest.raises(recovery_svc.RateLimited) as exc_info:
            recovery_svc._enforce_rate_limit(db, actor_user_id="super_admin_id")
        assert exc_info.value.window == "daily"


# ---------------------------------------------------------------------------
# Email body composition
# ---------------------------------------------------------------------------


def test_build_email_body_includes_actor_and_ticket():
    target = MagicMock()
    target.email = "user@example.com"
    subject, body = recovery_svc._build_email_body(
        target_user=target,
        actor_user_id="super_id",
        actor_username="Eiman",
        justification="This is the justification",
        ticket_id="OPS-9999",
        timestamp=datetime(2026, 5, 13, 22, 0, 0, tzinfo=timezone.utc),
    )
    assert "Eiman" in body
    assert "OPS-9999" in body
    assert "This is the justification" in body
    assert "2026-05-13" in body
    assert subject == "Your MFA was reset by an administrator"


def test_build_email_body_truncates_long_justification():
    target = MagicMock()
    long_just = "x" * 200
    subject, body = recovery_svc._build_email_body(
        target_user=target,
        actor_user_id="super_id",
        actor_username="Eiman",
        justification=long_just,
        ticket_id="T1",
        timestamp=datetime.now(timezone.utc),
    )
    assert "..." in body


# ---------------------------------------------------------------------------
# Recovery exception classes
# ---------------------------------------------------------------------------


def test_exception_class_hierarchy():
    assert issubclass(recovery_svc.StepUpMissing, recovery_svc.RecoveryError)
    assert issubclass(recovery_svc.RateLimited, recovery_svc.RecoveryError)
    assert issubclass(recovery_svc.UserNotInTenant, recovery_svc.RecoveryError)
    assert issubclass(recovery_svc.EmailDeliveryFailed, recovery_svc.RecoveryError)
    assert issubclass(recovery_svc.RecoveryError, RuntimeError)


def test_authority_denial_happens_after_authoritative_recovery_commit() -> None:
    db = MagicMock()
    row = MagicMock(
        id="request-1",
        target_user_id="target-1",
        org_id="org-1",
        justification="Lost authenticator device and requested recovery",
        ticket_id="OPS-1",
    )
    target = MagicMock(id="target-1", org_id="org-1", email="user@example.com")
    disable_result = {
        "previous_status": "enabled",
        "actions_taken": ["mfa_disabled"],
        "revoked_sessions": 1,
        "invalidated_codes": 2,
    }

    with (
        patch.object(recovery_svc, "get_by_id", return_value=target),
        patch.object(
            recovery_svc, "admin_force_disable", return_value=disable_result
        ) as force_disable,
        patch.object(
            recovery_svc,
            "_stage_recovery_notification",
            return_value=MagicMock(id="outbox-1"),
        ),
        patch.object(recovery_svc, "audit_record"),
        patch.object(
            recovery_svc,
            "deliver_mfa_recovery_notification",
            side_effect=recovery_svc.EmailDeliveryFailed("kill_switch_active"),
        ) as deliver,
        pytest.raises(recovery_svc.EmailDeliveryFailed, match="kill_switch_active"),
    ):
        recovery_svc._execute_recovery(
            db,
            row=row,
            actor_user_id="owner-1",
            actor_username="Owner",
        )

    db.commit.assert_called_once_with()
    db.rollback.assert_not_called()
    deliver.assert_called_once_with("outbox-1")
    assert row.status == recovery_svc.RECOVERY_STATUS_EXECUTED
    assert force_disable.call_args.kwargs["commit"] is False


def test_recovery_transition_commit_failure_makes_zero_notification_calls() -> None:
    db = MagicMock()
    db.commit.side_effect = RuntimeError("transition commit unavailable")
    row = MagicMock(
        id="request-commit-fail",
        target_user_id="target-1",
        org_id="org-1",
        justification="Lost authenticator device and requested recovery",
        ticket_id="OPS-2",
    )
    target = MagicMock(id="target-1", org_id="org-1", email="user@example.com")
    disable_result = {
        "previous_status": "enabled",
        "actions_taken": ["mfa_disabled"],
        "revoked_sessions": 1,
        "invalidated_codes": 2,
    }

    with (
        patch.object(recovery_svc, "get_by_id", return_value=target),
        patch.object(recovery_svc, "admin_force_disable", return_value=disable_result),
        patch.object(
            recovery_svc,
            "_stage_recovery_notification",
            return_value=MagicMock(id="outbox-commit-fail"),
        ),
        patch.object(recovery_svc, "audit_record"),
        patch.object(recovery_svc, "deliver_mfa_recovery_notification") as deliver,
        pytest.raises(RuntimeError, match="transition commit unavailable"),
    ):
        recovery_svc._execute_recovery(
            db,
            row=row,
            actor_user_id="owner-1",
            actor_username="Owner",
        )

    deliver.assert_not_called()
