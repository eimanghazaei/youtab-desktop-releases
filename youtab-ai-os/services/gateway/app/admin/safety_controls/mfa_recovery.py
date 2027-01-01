"""Phase 5.F.1.2 + 5.F.1.3 — orchestration of super_admin MFA recovery
with optional dual-control (four-eye) approval.

State machine (Phase 5.F.1.3 §3 + §5):

    [submit]   pending → approved → executed
    [submit]   pending → denied
    [submit]   pending → denied_stale
    [submit]   pending → expired (lazy on read at 24h)

Terminal states: executed, email_failed (legacy), denied, denied_stale, expired.
Notification delivery has its own durable outbox state machine and never
changes an authoritative recovery back to a pre-recovery state.

When ``MFA_ADMIN_RECOVERY_FOUR_EYE_REQUIRED=true`` (default):
- ``submit_recovery_request`` creates a pending row, audits
  ``mfa_admin_recovery_requested``, returns the pending shape (202).
- ``approve_recovery_request`` runs the second-actor + step-up checks,
  CAS-updates status → 'approved', then calls
  ``execute_recovery_request`` which performs the actual recovery.

When ``MFA_ADMIN_RECOVERY_FOUR_EYE_REQUIRED=false`` (testing only):
- ``recover_user_mfa_directly`` runs the full 5.F.1.2 synchronous flow
  WITHOUT creating a row in ``mfa_recovery_requests``. Audit chain
  collapses to just ``mfa_admin_recovered``.

The 5.F.1.2 trust-boundary invariant still holds: the service module
trusts the route layer's ``require_super_admin()``. The DB CHECK
constraint enforces the two-actor invariant (approved_by !=
requested_by) at the data layer regardless of any app-level bug.
"""
from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from app.admin.safety_controls import audit_kinds
from app.admin.safety_controls.schemas import (
    MfaRecoveryPendingResponse,
    MfaRecoveryResponse,
    RecoveryQueueItem,
    RecoveryRequestDetail,
)
from app.admin.safety_controls.schemas import (
    MfaRecoveryRequest as MfaRecoveryRequestSchema,
)
from app.auth.audit import record as audit_record
from app.auth.db_users import get_by_id
from app.auth.mfa_service import (
    MfaNotEnrolled,
    admin_force_disable,
    has_valid_step_up,
)
from app.db.database import SessionLocal
from app.db.mfa_recovery_models import (
    MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN,
    MFA_NOTIFICATION_FAILED,
    MFA_NOTIFICATION_PENDING,
    MFA_NOTIFICATION_SENDING,
    MFA_NOTIFICATION_SENT,
    RECOVERY_STATUS_APPROVED,
    RECOVERY_STATUS_DENIED,
    RECOVERY_STATUS_DENIED_STALE,
    RECOVERY_STATUS_EXECUTED,
    RECOVERY_STATUS_EXPIRED,
    RECOVERY_STATUS_PENDING,
    MfaRecoveryNotificationOutbox,
    MfaRecoveryRequest,
)
from app.db.user_models import AuthAuditLog, User
from app.email_verify.sender import SmtpRelayError, SmtpRelayIndeterminateError
from app.email_verify.sender import send as smtp_send
from app.security.effect_kill_switch import EffectKillSwitchRefused
from sqlalchemy import update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


FOUR_EYE_REQUIRED_ENV: str = "MFA_ADMIN_RECOVERY_FOUR_EYE_REQUIRED"


def _four_eye_required() -> bool:
    """Default ``true``. Operator can override via env to ``false`` for
    testing (never in production)."""
    return os.getenv(FOUR_EYE_REQUIRED_ENV, "true").strip().lower() not in {
        "false", "0", "no", "off",
    }


def _hourly_cap() -> int:
    try:
        return int(os.getenv("MFA_ADMIN_RECOVERY_HOURLY_CAP", "3"))
    except ValueError:
        return 3


def _daily_cap() -> int:
    try:
        return int(os.getenv("MFA_ADMIN_RECOVERY_DAILY_CAP", "20"))
    except ValueError:
        return 20


STEP_UP_SCOPE: str = "mfa_recovery"
"""Scope for SUBMITTING a recovery request (5.F.1.2 unchanged)."""

STEP_UP_SCOPE_APPROVAL: str = "mfa_recovery_approval"
"""Scope for APPROVING a recovery request (5.F.1.3 — distinct so a
single TOTP grant does not cover both actions)."""

REQUEST_TTL_HOURS: int = 24


# ---------------------------------------------------------------------------
# Exception types — mapped to RFC 7807 problem detail by the route layer.
# ---------------------------------------------------------------------------


class RecoveryError(RuntimeError):
    """Base class for recovery-orchestration rejections."""


class StepUpMissing(RecoveryError):
    """Actor has no valid step-up grant for the relevant scope. → HTTP 403."""


class RateLimited(RecoveryError):
    """Actor exceeded the hourly or daily cap. → HTTP 429."""

    def __init__(self, window: str, cap: int, observed: int):
        self.window = window
        self.cap = cap
        self.observed = observed
        super().__init__(f"rate_limited_{window} cap={cap} observed={observed}")


class UserNotInTenant(RecoveryError):
    """Target user not found OR user.org_id != path_org_id. → HTTP 404."""


class EmailDeliveryFailed(RecoveryError):
    """Authoritative recovery committed but its notification was refused."""


class RecoveryNotificationIndeterminate(EmailDeliveryFailed):
    """Provider accepted; durable delivery acknowledgement needs reconciliation."""


class RecoveryStatePersistenceFailed(RecoveryError):  # noqa: N818 - domain state
    """Rollback succeeded but durable terminal-state persistence failed."""


class RequestNotFound(RecoveryError):
    """Recovery request id does not exist. → HTTP 404."""


class RequestAlreadyResolved(RecoveryError):
    """CAS race lost — another approver already terminalised. → HTTP 409."""


class RequestAlreadyPending(RecoveryError):
    """UNIQUE partial index violated — pending request for this target
    already exists. → HTTP 409."""


class RequestExpired(RecoveryError):
    """Pending request past its 24h TTL. → HTTP 410."""


class SelfApprovalForbidden(RecoveryError):
    """Actor tried to approve their own request. → HTTP 403."""


class TargetUserIdMismatch(RecoveryError):
    """confirmed_target_user_id != path user_id. → HTTP 422."""


class StaleRequest(RecoveryError):
    """At approve-time, the 5.F.1.2 invariants no longer hold (target
    user moved, MFA already disabled, etc.). → HTTP 409."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(UTC)


def _new_request_id() -> str:
    return str(uuid.uuid4())


def _count_recent_requests(
    db: Session, *, actor_user_id: str, window_seconds: int
) -> int:
    """Count submission attempts (any status) by this actor in the window."""
    cutoff = _now() - timedelta(seconds=window_seconds)
    return (
        db.query(MfaRecoveryRequest)
        .filter(
            MfaRecoveryRequest.requested_by_user_id == actor_user_id,
            MfaRecoveryRequest.requested_at >= cutoff,
        )
        .count()
    )


def _enforce_rate_limit(db: Session, *, actor_user_id: str) -> None:
    hourly = _count_recent_requests(
        db, actor_user_id=actor_user_id, window_seconds=3600
    )
    cap_h = _hourly_cap()
    if hourly >= cap_h:
        raise RateLimited(window="hourly", cap=cap_h, observed=hourly)
    daily = _count_recent_requests(
        db, actor_user_id=actor_user_id, window_seconds=86400
    )
    cap_d = _daily_cap()
    if daily >= cap_d:
        raise RateLimited(window="daily", cap=cap_d, observed=daily)


def _build_email_body(
    *,
    target_user: User,
    actor_user_id: str,
    actor_username: str | None,
    justification: str,
    ticket_id: str,
    timestamp: datetime,
) -> tuple[str, str]:
    subject = "Your MFA was reset by an administrator"
    just_preview = (justification[:77] + "...") if len(justification) > 80 else justification
    text = (
        "Hello,\n\n"
        "An administrator on your account just reset your multi-factor "
        "authentication (MFA). To regain access, you will need to "
        "log in with your password, set a new password when prompted, "
        "and then re-enrol MFA on a device you control.\n\n"
        f"Administrator: {actor_username or actor_user_id}\n"
        f"Time (UTC): {timestamp.isoformat()}\n"
        f"Ticket: {ticket_id}\n"
        f"Reason (excerpt): {just_preview}\n\n"
        "If you did NOT expect this, please contact your security "
        "team immediately.\n\n"
        "— Youtab AI OS"
    )
    return subject, text


def _stage_recovery_notification(
    db: Session,
    *,
    recovery_request_id: str | None,
    org_id: str,
    target_user_id: str,
    recipient: str,
    subject: str,
    text_body: str,
    idempotency_key: str,
) -> MfaRecoveryNotificationOutbox:
    """Stage an immutable delivery intent in the recovery transaction."""
    row = MfaRecoveryNotificationOutbox(
        id=str(uuid.uuid4()),
        recovery_request_id=recovery_request_id,
        org_id=org_id,
        target_user_id=target_user_id,
        idempotency_key=idempotency_key,
        recipient=recipient,
        subject=subject,
        text_body=text_body,
        message_id=f"<mfa-recovery-{uuid.uuid4().hex}@youtab.io>",
        status=MFA_NOTIFICATION_PENDING,
    )
    db.add(row)
    db.flush()
    return row


def _mark_notification_indeterminate(
    outbox_id: str,
    *,
    provider_message_id: str,
    session_factory=SessionLocal,
) -> bool:
    """Persist provider acceptance after a failed/unknown acknowledgement."""
    fresh = session_factory()
    try:
        row = (
            fresh.query(MfaRecoveryNotificationOutbox)
            .filter(MfaRecoveryNotificationOutbox.id == outbox_id)
            .with_for_update()
            .one()
        )
        if row.status == MFA_NOTIFICATION_SENT:
            fresh.rollback()
            return True
        row.status = MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN
        row.provider_message_id = provider_message_id
        row.accepted_at = _now()
        row.last_error = "provider_accepted_delivery_ack_commit_unknown"
        fresh.commit()
        return False
    except Exception as exc:
        fresh.rollback()
        raise RecoveryStatePersistenceFailed(
            "mfa_recovery_notification_indeterminate_state_not_persisted"
        ) from exc
    finally:
        fresh.close()


def _mark_notification_provider_outcome_unknown(
    outbox_id: str,
    *,
    reason: str,
    session_factory=SessionLocal,
) -> None:
    """Persist post-DATA uncertainty without inventing acceptance evidence."""
    fresh = session_factory()
    try:
        row = (
            fresh.query(MfaRecoveryNotificationOutbox)
            .filter(MfaRecoveryNotificationOutbox.id == outbox_id)
            .with_for_update()
            .one()
        )
        if row.status == MFA_NOTIFICATION_SENT:
            fresh.rollback()
            return
        row.status = MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN
        row.last_error = reason
        fresh.commit()
    except Exception as exc:
        fresh.rollback()
        raise RecoveryStatePersistenceFailed(
            "mfa_recovery_notification_indeterminate_state_not_persisted"
        ) from exc
    finally:
        fresh.close()


def deliver_mfa_recovery_notification(
    outbox_id: str,
    *,
    session_factory=SessionLocal,
) -> str:
    """Deliver or reconcile one durable intent without duplicate mutation.

    ``sending`` is committed before SMTP. A retry of ``sending`` never sends;
    it becomes explicit indeterminate state. A persisted provider acceptance
    is reconciled to ``sent`` without touching the network again.
    """
    db = session_factory()
    try:
        row = (
            db.query(MfaRecoveryNotificationOutbox)
            .filter(MfaRecoveryNotificationOutbox.id == outbox_id)
            .with_for_update()
            .one()
        )
        if row.status == MFA_NOTIFICATION_SENT:
            db.rollback()
            return MFA_NOTIFICATION_SENT
        if row.status == MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN:
            if row.provider_message_id is None or row.accepted_at is None:
                db.rollback()
                raise RecoveryNotificationIndeterminate(
                    "previous_delivery_attempt_has_unknown_provider_outcome"
                )
            row.status = MFA_NOTIFICATION_SENT
            row.sent_at = row.accepted_at or _now()
            row.last_error = None
            db.commit()
            return MFA_NOTIFICATION_SENT
        if row.status == MFA_NOTIFICATION_SENDING:
            row.status = MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN
            row.last_error = "previous_delivery_attempt_has_unknown_provider_outcome"
            db.commit()
            raise RecoveryNotificationIndeterminate(row.last_error)

        row.status = MFA_NOTIFICATION_SENDING
        row.attempt_count = int(row.attempt_count or 0) + 1
        row.last_error = None
        recipient = row.recipient
        subject = row.subject
        text_body = row.text_body
        message_id = row.message_id
        db.commit()

        try:
            result = smtp_send(
                to_address=recipient,
                subject=subject,
                text_body=text_body,
                message_id=message_id,
                db=db,
            )
        except SmtpRelayIndeterminateError as exc:
            db.rollback()
            _mark_notification_provider_outcome_unknown(
                outbox_id,
                reason=exc.code,
                session_factory=session_factory,
            )
            raise RecoveryNotificationIndeterminate(exc.code) from exc
        except (SmtpRelayError, EffectKillSwitchRefused) as exc:
            db.rollback()
            failed = db.get(MfaRecoveryNotificationOutbox, outbox_id)
            if failed is None:
                raise RecoveryStatePersistenceFailed("mfa_notification_outbox_missing") from exc
            failed.status = MFA_NOTIFICATION_FAILED
            failed.last_error = str(exc)
            db.commit()
            raise EmailDeliveryFailed(str(exc)) from exc

        provider_message_id = result.message_id
        accepted_at = _now()
        delivered = db.get(MfaRecoveryNotificationOutbox, outbox_id)
        if delivered is None:
            raise RecoveryStatePersistenceFailed("mfa_notification_outbox_missing")
        delivered.status = MFA_NOTIFICATION_SENT
        delivered.provider_message_id = provider_message_id
        delivered.accepted_at = accepted_at
        delivered.sent_at = accepted_at
        try:
            db.commit()
        except Exception as exc:
            db.rollback()
            acknowledgement_was_committed = _mark_notification_indeterminate(
                outbox_id,
                provider_message_id=provider_message_id,
                session_factory=session_factory,
            )
            if acknowledgement_was_committed:
                return MFA_NOTIFICATION_SENT
            raise RecoveryNotificationIndeterminate(
                "provider_accepted_delivery_ack_commit_unknown"
            ) from exc
        return MFA_NOTIFICATION_SENT
    finally:
        db.close()


def retry_mfa_recovery_notification(
    recovery_request_id: str,
    *,
    session_factory=SessionLocal,
) -> str:
    """Resolve the durable intent for an already-authoritative request."""
    lookup = session_factory()
    try:
        row = (
            lookup.query(MfaRecoveryNotificationOutbox)
            .filter(
                MfaRecoveryNotificationOutbox.recovery_request_id
                == recovery_request_id
            )
            .one_or_none()
        )
        if row is None:
            raise RequestNotFound("recovery notification intent not found")
        outbox_id = row.id
        lookup.rollback()
    finally:
        lookup.close()
    return deliver_mfa_recovery_notification(
        outbox_id,
        session_factory=session_factory,
    )


def _to_detail(row: MfaRecoveryRequest) -> RecoveryRequestDetail:
    return RecoveryRequestDetail(
        request_id=row.id,
        org_id=row.org_id,
        target_user_id=row.target_user_id,
        requested_by_user_id=row.requested_by_user_id,
        approved_by_user_id=row.approved_by_user_id,
        status=row.status,
        justification=row.justification,
        ticket_id=row.ticket_id,
        deny_reason=row.deny_reason,
        requested_at=row.requested_at.isoformat() if row.requested_at else "",
        expires_at=row.expires_at.isoformat() if row.expires_at else "",
        approved_at=row.approved_at.isoformat() if row.approved_at else None,
        denied_at=row.denied_at.isoformat() if row.denied_at else None,
        executed_at=row.executed_at.isoformat() if row.executed_at else None,
    )


# ---------------------------------------------------------------------------
# Submit (Phase 5.F.1.3 — replaces 5.F.1.2 synchronous path when four-eye on)
# ---------------------------------------------------------------------------


def submit_recovery_request(
    db: Session,
    *,
    actor_user_id: str,
    actor_username: str | None,
    target_org_id: str,
    target_user_id: str,
    body: MfaRecoveryRequestSchema,
    ip: str | None = None,
    ua: str | None = None,
    request_id: str | None = None,
) -> MfaRecoveryPendingResponse:
    """Create a pending recovery request after running rate-limit +
    step-up + target-exists checks. Returns the 202 Accepted shape."""
    # 1. Rate limit (counts ALL submits — denied + expired also count).
    try:
        _enforce_rate_limit(db, actor_user_id=actor_user_id)
    except RateLimited as exc:
        audit_record(
            db,
            kind=audit_kinds.MFA_ADMIN_RECOVERY_RATE_LIMITED,
            org_id=target_org_id,
            user_id=target_user_id,
            actor_user_id=actor_user_id,
            payload={
                "window": exc.window,
                "cap": exc.cap,
                "observed": exc.observed,
                "ticket_id": body.ticket_id,
            },
            ip_address=ip,
            user_agent=ua,
            request_id=request_id,
            commit=True,
        )
        raise

    # 2. Step-up freshness — requester needs mfa_recovery (not _approval).
    if not has_valid_step_up(db, user_id=actor_user_id, scope=STEP_UP_SCOPE):
        audit_record(
            db,
            kind=audit_kinds.MFA_ADMIN_RECOVERY_STEP_UP_MISSING,
            org_id=target_org_id,
            user_id=target_user_id,
            actor_user_id=actor_user_id,
            payload={
                "required_scope": STEP_UP_SCOPE,
                "ticket_id": body.ticket_id,
            },
            ip_address=ip,
            user_agent=ua,
            request_id=request_id,
            commit=True,
        )
        raise StepUpMissing("step_up_required_for_mfa_recovery")

    # 3. Target user must exist + belong to the path tenant.
    target = get_by_id(db, target_user_id)
    if target is None or target.org_id != target_org_id:
        raise UserNotInTenant("user_not_in_tenant")

    # 4. Insert the pending row. UNIQUE partial index catches duplicates.
    now = _now()
    expires = now + timedelta(hours=REQUEST_TTL_HOURS)
    new_id = _new_request_id()
    row = MfaRecoveryRequest(
        id=new_id,
        org_id=target_org_id,
        target_user_id=target_user_id,
        requested_by_user_id=actor_user_id,
        status=RECOVERY_STATUS_PENDING,
        justification=body.justification,
        ticket_id=body.ticket_id,
        requested_at=now,
        expires_at=expires,
        ip_address=ip,
        user_agent=ua,
        request_id_hdr=request_id,
    )
    db.add(row)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise RequestAlreadyPending(
            "another pending request already exists for this target"
        )

    # 5. Audit emission (own commit — already committed the row).
    audit_record(
        db,
        kind=audit_kinds.MFA_ADMIN_RECOVERY_REQUESTED,
        org_id=target_org_id,
        user_id=target_user_id,
        actor_user_id=actor_user_id,
        payload={
            "request_id": new_id,
            "target_user_id": target_user_id,
            "justification": body.justification,
            "ticket_id": body.ticket_id,
            "expires_at": expires.isoformat(),
        },
        ip_address=ip,
        user_agent=ua,
        request_id=request_id,
        commit=True,
    )

    return MfaRecoveryPendingResponse(
        request_id=new_id,
        status=RECOVERY_STATUS_PENDING,
        target_user_id=target_user_id,
        org_id=target_org_id,
        requested_by_user_id=actor_user_id,
        requested_at=now.isoformat(),
        expires_at=expires.isoformat(),
        approval_endpoint=f"/v1/admin/mfa-recovery-requests/{new_id}/approve",
        next_step_for_admin=(
            "A different super_admin must call the approval endpoint with a "
            f"valid {STEP_UP_SCOPE_APPROVAL} step-up grant and the "
            "confirmed_target_user_id matching the target's user_id."
        ),
    )


# ---------------------------------------------------------------------------
# Phase 5.F.1.4.a — denial/expiry notification helper
# ---------------------------------------------------------------------------


def _notify_requester_terminal(
    db: Session,
    *,
    row: MfaRecoveryRequest,
    terminal_state: str,
    actor_user_id: str | None = None,
    deny_reason: str | None = None,
    ip: str | None = None,
    ua: str | None = None,
    request_id_hdr: str | None = None,
) -> tuple[bool, str | None]:
    """Send the terminal-state notification email to the requester.

    Returns a 2-tuple (success, skip_reason):
    - ``(True, None)`` — email accepted by SMTP relay.
    - ``(False, 'no_email_on_file')`` — requester has no email; SKIP send.
    - ``(False, 'user_not_found')`` — requester user row missing.
    - ``(False, 'smtp_failed')`` — SMTP raised; ``_notification_failed``
      audit row also emitted with the error detail.
    - ``(False, 'unexpected')`` — non-SMTP exception during send;
      defensive catch-all so the function NEVER escapes.

    Trust boundary: the caller trusts this function to handle all
    email-related failures gracefully and never raise. The
    denial/expiry transition is NOT rolled back on email failure
    (operator decision 2026-05-14, §2.4 of design doc).
    """
    timestamp = _now().isoformat()
    requester = get_by_id(db, row.requested_by_user_id)

    if requester is None:
        # The requester user row vanished between submit and terminal
        # transition. Audit the failure with full structured payload.
        audit_record(
            db,
            kind=audit_kinds.MFA_ADMIN_RECOVERY_NOTIFICATION_FAILED,
            org_id=row.org_id,
            user_id=row.requested_by_user_id,
            actor_user_id=actor_user_id or "__system_notification__",
            payload={
                "request_id": row.id,
                "requested_by_user_id": row.requested_by_user_id,
                "terminal_state": terminal_state,
                "failure_class": "user_not_found",
                "failure_message": "requester User row not found",
                "timestamp_utc": timestamp,
                "to_email_present": False,
            },
            ip_address=ip,
            user_agent=ua,
            request_id=request_id_hdr,
            commit=True,
        )
        return (False, "user_not_found")

    to_email = (requester.email or "").strip()
    if not to_email:
        audit_record(
            db,
            kind=audit_kinds.MFA_ADMIN_RECOVERY_NOTIFICATION_FAILED,
            org_id=row.org_id,
            user_id=row.requested_by_user_id,
            actor_user_id=actor_user_id or "__system_notification__",
            payload={
                "request_id": row.id,
                "requested_by_user_id": row.requested_by_user_id,
                "terminal_state": terminal_state,
                "failure_class": "no_email_on_file",
                "failure_message": "requester User.email is null or empty",
                "timestamp_utc": timestamp,
                "to_email_present": False,
            },
            ip_address=ip,
            user_agent=ua,
            request_id=request_id_hdr,
            commit=True,
        )
        return (False, "no_email_on_file")

    # Build plain-text body (no HTML, no clickable links — §2.2 anti-phishing).
    just_preview = (
        (row.justification[:77] + "...")
        if row.justification and len(row.justification) > 80
        else (row.justification or "")
    )

    if terminal_state == "denied":
        subject = "Your MFA recovery request was denied"
        deny_preview = (
            (deny_reason[:77] + "...") if deny_reason and len(deny_reason) > 80
            else (deny_reason or "(no reason provided)")
        )
        text_body = (
            "Hello,\n\n"
            "Your MFA recovery request has been denied by another "
            "super_admin.\n\n"
            f"Request ID: {row.id}\n"
            f"Target user ID: {row.target_user_id}\n"
            f"Ticket: {row.ticket_id}\n"
            f"Submitted at (UTC): "
            f"{row.requested_at.isoformat() if row.requested_at else ''}\n"
            f"Denied by user ID: {actor_user_id or '(unknown)'}\n"
            f"Denial reason (excerpt): {deny_preview}\n"
            f"Your justification (excerpt): {just_preview}\n\n"
            "To view the full audit trail, go to your admin console "
            f"and visit /v1/admin/mfa-recovery-requests/{row.id}.\n\n"
            "If you believe this denial was incorrect, contact the "
            "denying super_admin via your standard out-of-band channel "
            "(do NOT reply to this email).\n\n"
            "— Youtab AI OS"
        )
    elif terminal_state == "expired":
        subject = "Your MFA recovery request expired"
        text_body = (
            "Hello,\n\n"
            "Your MFA recovery request expired without being approved. "
            "Recovery requests automatically expire after 24 hours; "
            "the request can no longer be approved or executed.\n\n"
            f"Request ID: {row.id}\n"
            f"Target user ID: {row.target_user_id}\n"
            f"Ticket: {row.ticket_id}\n"
            f"Submitted at (UTC): "
            f"{row.requested_at.isoformat() if row.requested_at else ''}\n"
            f"Expired at (UTC): "
            f"{row.expires_at.isoformat() if row.expires_at else ''}\n"
            f"Your justification (excerpt): {just_preview}\n\n"
            "If the target user still needs MFA recovery, submit a new "
            "request via your admin console.\n\n"
            "— Youtab AI OS"
        )
    else:
        # Defensive: caller passed an unexpected terminal_state.
        audit_record(
            db,
            kind=audit_kinds.MFA_ADMIN_RECOVERY_NOTIFICATION_FAILED,
            org_id=row.org_id,
            user_id=row.requested_by_user_id,
            actor_user_id=actor_user_id or "__system_notification__",
            payload={
                "request_id": row.id,
                "requested_by_user_id": row.requested_by_user_id,
                "terminal_state": terminal_state,
                "failure_class": "unexpected_exception",
                "failure_message": f"unexpected terminal_state: {terminal_state!r}",
                "timestamp_utc": timestamp,
                "to_email_present": True,
            },
            ip_address=ip,
            user_agent=ua,
            request_id=request_id_hdr,
            commit=True,
        )
        return (False, "unexpected")

    try:
        smtp_send(to_address=to_email, subject=subject, text_body=text_body, db=db)
    except SmtpRelayIndeterminateError as exc:
        audit_record(
            db,
            kind=audit_kinds.MFA_ADMIN_RECOVERY_NOTIFICATION_FAILED,
            org_id=row.org_id,
            user_id=row.requested_by_user_id,
            actor_user_id=actor_user_id or "__system_notification__",
            payload={
                "request_id": row.id,
                "requested_by_user_id": row.requested_by_user_id,
                "terminal_state": terminal_state,
                "failure_class": "smtp_delivery_indeterminate",
                "failure_message": str(exc),
                "timestamp_utc": timestamp,
                "to_email_present": True,
                "automatic_resend": False,
            },
            ip_address=ip,
            user_agent=ua,
            request_id=request_id_hdr,
            commit=True,
        )
        return (False, "smtp_indeterminate")
    except SmtpRelayError as exc:
        audit_record(
            db,
            kind=audit_kinds.MFA_ADMIN_RECOVERY_NOTIFICATION_FAILED,
            org_id=row.org_id,
            user_id=row.requested_by_user_id,
            actor_user_id=actor_user_id or "__system_notification__",
            payload={
                "request_id": row.id,
                "requested_by_user_id": row.requested_by_user_id,
                "terminal_state": terminal_state,
                "failure_class": "smtp_relay_error",
                "failure_message": str(exc),
                "timestamp_utc": timestamp,
                "to_email_present": True,
            },
            ip_address=ip,
            user_agent=ua,
            request_id=request_id_hdr,
            commit=True,
        )
        return (False, "smtp_failed")
    except Exception as exc:
        audit_record(
            db,
            kind=audit_kinds.MFA_ADMIN_RECOVERY_NOTIFICATION_FAILED,
            org_id=row.org_id,
            user_id=row.requested_by_user_id,
            actor_user_id=actor_user_id or "__system_notification__",
            payload={
                "request_id": row.id,
                "requested_by_user_id": row.requested_by_user_id,
                "terminal_state": terminal_state,
                "failure_class": "unexpected_exception",
                "failure_message": repr(exc),
                "timestamp_utc": timestamp,
                "to_email_present": True,
            },
            ip_address=ip,
            user_agent=ua,
            request_id=request_id_hdr,
            commit=True,
        )
        return (False, "unexpected")

    return (True, None)


# ---------------------------------------------------------------------------
# Execute (called from approve_recovery_request OR — when four-eye is OFF —
# directly from the route layer's synchronous path)
# ---------------------------------------------------------------------------


def _execute_recovery(
    db: Session,
    *,
    row: MfaRecoveryRequest,
    actor_user_id: str,
    actor_username: str | None,
    ip: str | None = None,
    ua: str | None = None,
    request_id: str | None = None,
) -> MfaRecoveryResponse:
    """Commit recovery + notification intent, then externalize the intent."""
    # Re-validate target — defends against state drift between submit
    # and approve (Phase 5.F.1.3 §2.5 stale-state defence).
    target = get_by_id(db, row.target_user_id)
    if target is None or target.org_id != row.org_id:
        row.status = RECOVERY_STATUS_DENIED_STALE
        row.denied_at = _now()
        row.deny_reason = "stale: target user moved or removed"
        db.commit()
        raise StaleRequest("target user no longer valid")

    try:
        result = admin_force_disable(
            db,
            target_user_id=row.target_user_id,
            actor_user_id=actor_user_id,
            ip=ip,
            ua=ua,
            commit=False,
        )
    except MfaNotEnrolled:
        row.status = RECOVERY_STATUS_DENIED_STALE
        row.denied_at = _now()
        row.deny_reason = "stale: target user has no active MFA"
        db.commit()
        raise

    # The security transition is authoritative before externalization.  The
    # outbox row, exact MIME Message-ID and audit commit atomically with it.
    timestamp = _now()
    subject, text_body = _build_email_body(
        target_user=target,
        actor_user_id=actor_user_id,
        actor_username=actor_username,
        justification=row.justification,
        ticket_id=row.ticket_id,
        timestamp=timestamp,
    )
    outbox = _stage_recovery_notification(
        db,
        recovery_request_id=row.id,
        org_id=row.org_id,
        target_user_id=row.target_user_id,
        recipient=target.email,
        subject=subject,
        text_body=text_body,
        idempotency_key=f"mfa-recovery-request:{row.id}",
    )
    row.status = RECOVERY_STATUS_EXECUTED
    row.executed_at = timestamp
    audit_record(
        db,
        kind=audit_kinds.MFA_ADMIN_RECOVERED,
        org_id=row.org_id,
        user_id=row.target_user_id,
        actor_user_id=actor_user_id,
        payload={
            "request_id": row.id,
            "previous_status": result["previous_status"],
            "actions_taken": result["actions_taken"] + ["email_queued"],
            "justification": row.justification,
            "ticket_id": row.ticket_id,
            "revoked_sessions": result["revoked_sessions"],
            "invalidated_codes": result["invalidated_codes"],
        },
        ip_address=ip,
        user_agent=ua,
        request_id=request_id,
        commit=False,
        strict=True,
    )
    db.commit()

    deliver_mfa_recovery_notification(outbox.id)

    return MfaRecoveryResponse(
        target_user_id=row.target_user_id,
        previous_status=result["previous_status"],
        actions_taken=result["actions_taken"] + ["email_sent"],
        revoked_sessions=result["revoked_sessions"],
        invalidated_codes=result["invalidated_codes"],
        audit_row_id=None,  # caller can re-query if needed
        next_step_for_user=(
            "Log in with your password, change it when prompted, then "
            "re-enrol MFA via /v1/auth/mfa/enrol/start."
        ),
    )


# ---------------------------------------------------------------------------
# Approve (second super_admin runs through this)
# ---------------------------------------------------------------------------


def approve_recovery_request(
    db: Session,
    *,
    request_id: str,
    actor_user_id: str,
    actor_username: str | None,
    confirmed_target_user_id: str,
    ip: str | None = None,
    ua: str | None = None,
    request_id_hdr: str | None = None,
) -> MfaRecoveryResponse:
    row = (
        db.query(MfaRecoveryRequest)
        .filter(MfaRecoveryRequest.id == request_id)
        .first()
    )
    if row is None:
        raise RequestNotFound("recovery request not found")

    # 1. Two-actor invariant — app layer (DB CHECK is the floor).
    if row.requested_by_user_id == actor_user_id:
        audit_record(
            db,
            kind=audit_kinds.MFA_ADMIN_RECOVERY_SELF_APPROVAL_BLOCKED,
            org_id=row.org_id,
            user_id=row.target_user_id,
            actor_user_id=actor_user_id,
            payload={"request_id": row.id},
            ip_address=ip,
            user_agent=ua,
            request_id=request_id_hdr,
            commit=True,
        )
        raise SelfApprovalForbidden("cannot approve your own request")

    # 2. Target-user retyping (anti-rubber-stamp — §2.7).
    if confirmed_target_user_id != row.target_user_id:
        audit_record(
            db,
            kind=audit_kinds.MFA_ADMIN_RECOVERY_TARGET_MISMATCH,
            org_id=row.org_id,
            user_id=row.target_user_id,
            actor_user_id=actor_user_id,
            payload={
                "request_id": row.id,
                "expected": row.target_user_id,
                "received": confirmed_target_user_id,
            },
            ip_address=ip,
            user_agent=ua,
            request_id=request_id_hdr,
            commit=True,
        )
        raise TargetUserIdMismatch("confirmed_target_user_id does not match")

    # 3. Step-up freshness — approver needs mfa_recovery_approval (distinct).
    if not has_valid_step_up(db, user_id=actor_user_id, scope=STEP_UP_SCOPE_APPROVAL):
        audit_record(
            db,
            kind=audit_kinds.MFA_ADMIN_RECOVERY_STEP_UP_MISSING,
            org_id=row.org_id,
            user_id=row.target_user_id,
            actor_user_id=actor_user_id,
            payload={
                "request_id": row.id,
                "required_scope": STEP_UP_SCOPE_APPROVAL,
            },
            ip_address=ip,
            user_agent=ua,
            request_id=request_id_hdr,
            commit=True,
        )
        raise StepUpMissing("step_up_required_for_mfa_recovery_approval")

    # 4. Expiration check (lazy — flip status if past TTL).
    now = _now()
    if row.expires_at <= now:
        # CAS update to expired (only if still pending).
        result = db.execute(
            update(MfaRecoveryRequest)
            .where(
                MfaRecoveryRequest.id == row.id,
                MfaRecoveryRequest.status == RECOVERY_STATUS_PENDING,
            )
            .values(status=RECOVERY_STATUS_EXPIRED)
        )
        db.commit()
        if cast("CursorResult[Any]", result).rowcount > 0:
            # Phase 5.F.1.4.a — notify requester of expiry before audit.
            notif_ok, notif_skip = _notify_requester_terminal(
                db,
                row=row,
                terminal_state="expired",
                actor_user_id=actor_user_id,
                ip=ip,
                ua=ua,
                request_id_hdr=request_id_hdr,
            )
            audit_record(
                db,
                kind=audit_kinds.MFA_ADMIN_RECOVERY_EXPIRED,
                org_id=row.org_id,
                user_id=row.target_user_id,
                actor_user_id=actor_user_id,
                payload={
                    "request_id": row.id,
                    "requested_at": row.requested_at.isoformat(),
                    "expires_at": row.expires_at.isoformat(),
                    "notification_sent": notif_ok,
                    "notification_skip_reason": notif_skip,
                },
                ip_address=ip,
                user_agent=ua,
                request_id=request_id_hdr,
                commit=True,
            )
        raise RequestExpired("recovery request expired")

    # 5. CAS update: pending → approved (catches race condition §2.8).
    result = db.execute(
        update(MfaRecoveryRequest)
        .where(
            MfaRecoveryRequest.id == row.id,
            MfaRecoveryRequest.status == RECOVERY_STATUS_PENDING,
        )
        .values(
            status=RECOVERY_STATUS_APPROVED,
            approved_by_user_id=actor_user_id,
            approved_at=now,
        )
    )
    db.commit()
    if cast("CursorResult[Any]", result).rowcount == 0:
        db.refresh(row)
        resolved_status = row.status
        audit_record(
            db,
            kind=audit_kinds.MFA_ADMIN_RECOVERY_ALREADY_RESOLVED,
            org_id=row.org_id,
            user_id=row.target_user_id,
            actor_user_id=actor_user_id,
            payload={"request_id": row.id, "current_status": row.status},
            ip_address=ip,
            user_agent=ua,
            request_id=request_id_hdr,
            commit=True,
        )
        if resolved_status == RECOVERY_STATUS_EXECUTED:
            # A lost response/commit acknowledgement can make an authorized
            # caller retry approval after the transition already committed.
            # Re-drive only its durable intent; accepted/unknown never resends.
            retry_mfa_recovery_notification(row.id)
        raise RequestAlreadyResolved("recovery request already resolved")

    # 6. Approved audit + immediate execution.
    db.refresh(row)
    audit_record(
        db,
        kind=audit_kinds.MFA_ADMIN_RECOVERY_APPROVED,
        org_id=row.org_id,
        user_id=row.target_user_id,
        actor_user_id=actor_user_id,
        payload={
            "request_id": row.id,
            "approved_by": actor_user_id,
            "requested_by": row.requested_by_user_id,
            "ticket_id": row.ticket_id,
        },
        ip_address=ip,
        user_agent=ua,
        request_id=request_id_hdr,
        commit=True,
    )

    return _execute_recovery(
        db,
        row=row,
        actor_user_id=actor_user_id,
        actor_username=actor_username,
        ip=ip,
        ua=ua,
        request_id=request_id_hdr,
    )


# ---------------------------------------------------------------------------
# Deny
# ---------------------------------------------------------------------------


def deny_recovery_request(
    db: Session,
    *,
    request_id: str,
    actor_user_id: str,
    reason: str,
    ip: str | None = None,
    ua: str | None = None,
    request_id_hdr: str | None = None,
) -> RecoveryRequestDetail:
    row = (
        db.query(MfaRecoveryRequest)
        .filter(MfaRecoveryRequest.id == request_id)
        .first()
    )
    if row is None:
        raise RequestNotFound("recovery request not found")
    if row.requested_by_user_id == actor_user_id:
        # Two-actor invariant — also blocks self-DENIAL (operator can't
        # self-cancel via this route; that's deferred to 5.F.1.4 with a
        # separate "cancel my pending request" endpoint).
        raise SelfApprovalForbidden("cannot deny your own request")

    now = _now()
    result = db.execute(
        update(MfaRecoveryRequest)
        .where(
            MfaRecoveryRequest.id == row.id,
            MfaRecoveryRequest.status == RECOVERY_STATUS_PENDING,
        )
        .values(
            status=RECOVERY_STATUS_DENIED,
            denied_at=now,
            deny_reason=reason,
            approved_by_user_id=actor_user_id,  # records who denied
        )
    )
    db.commit()
    if cast("CursorResult[Any]", result).rowcount == 0:
        raise RequestAlreadyResolved("recovery request already resolved")

    db.refresh(row)

    # Phase 5.F.1.4.a — notify the requester of the denial before
    # writing the parent audit (so the audit payload can record
    # notification_sent + notification_skip_reason in one row).
    notif_ok, notif_skip = _notify_requester_terminal(
        db,
        row=row,
        terminal_state="denied",
        actor_user_id=actor_user_id,
        deny_reason=reason,
        ip=ip,
        ua=ua,
        request_id_hdr=request_id_hdr,
    )
    audit_record(
        db,
        kind=audit_kinds.MFA_ADMIN_RECOVERY_DENIED,
        org_id=row.org_id,
        user_id=row.target_user_id,
        actor_user_id=actor_user_id,
        payload={
            "request_id": row.id,
            "denied_by": actor_user_id,
            "deny_reason": reason,
            "notification_sent": notif_ok,
            "notification_skip_reason": notif_skip,
        },
        ip_address=ip,
        user_agent=ua,
        request_id=request_id_hdr,
        commit=True,
    )
    return _to_detail(row)


# ---------------------------------------------------------------------------
# Queue listing + detail
# ---------------------------------------------------------------------------


def list_recovery_queue(
    db: Session,
    *,
    actor_user_id: str,
    limit: int = 50,
    before_id: str | None = None,
) -> list[RecoveryQueueItem]:
    """Pending requests NOT submitted by the actor. Lazy-expires any
    pending rows past their 24h TTL."""
    limit = max(1, min(int(limit), 200))
    now = _now()

    # Lazy-expire first.
    expired_rows = (
        db.query(MfaRecoveryRequest)
        .filter(
            MfaRecoveryRequest.status == RECOVERY_STATUS_PENDING,
            MfaRecoveryRequest.expires_at <= now,
        )
        .all()
    )
    for er in expired_rows:
        er.status = RECOVERY_STATUS_EXPIRED
    if expired_rows:
        db.commit()
        for er in expired_rows:
            # Phase 5.F.1.4.a — notify requester of lazy expiry before audit.
            notif_ok, notif_skip = _notify_requester_terminal(
                db,
                row=er,
                terminal_state="expired",
                actor_user_id="__system_lazy_expiry__",
            )
            audit_record(
                db,
                kind=audit_kinds.MFA_ADMIN_RECOVERY_EXPIRED,
                org_id=er.org_id,
                user_id=er.target_user_id,
                actor_user_id="__system_lazy_expiry__",
                payload={
                    "request_id": er.id,
                    "requested_at": er.requested_at.isoformat(),
                    "expires_at": er.expires_at.isoformat(),
                    "notification_sent": notif_ok,
                    "notification_skip_reason": notif_skip,
                },
                commit=True,
            )

    # List approvable items.
    q = db.query(MfaRecoveryRequest).filter(
        MfaRecoveryRequest.status == RECOVERY_STATUS_PENDING,
        MfaRecoveryRequest.requested_by_user_id != actor_user_id,
    )
    if before_id:
        q = q.filter(MfaRecoveryRequest.id < before_id)
    rows = q.order_by(MfaRecoveryRequest.requested_at.desc()).limit(limit).all()

    return [
        RecoveryQueueItem(
            request_id=r.id,
            org_id=r.org_id,
            target_user_id=r.target_user_id,
            requested_by_user_id=r.requested_by_user_id,
            status=r.status,
            justification=r.justification,
            ticket_id=r.ticket_id,
            requested_at=r.requested_at.isoformat(),
            expires_at=r.expires_at.isoformat(),
        )
        for r in rows
    ]


def get_recovery_request_detail(
    db: Session, *, request_id: str
) -> RecoveryRequestDetail:
    row = (
        db.query(MfaRecoveryRequest)
        .filter(MfaRecoveryRequest.id == request_id)
        .first()
    )
    if row is None:
        raise RequestNotFound("recovery request not found")
    return _to_detail(row)


# ---------------------------------------------------------------------------
# Public entry — recover_user_mfa replaces the 5.F.1.2 synchronous function.
# When four-eye is on (default), goes through submit (returns pending).
# When four-eye is off, runs the synchronous direct path.
# ---------------------------------------------------------------------------


def recover_user_mfa(
    db: Session,
    *,
    actor_user_id: str,
    actor_username: str | None,
    target_org_id: str,
    target_user_id: str,
    body: MfaRecoveryRequestSchema,
    ip: str | None = None,
    ua: str | None = None,
    request_id: str | None = None,
):
    """Entry point called from the route layer.

    Returns either:
    - ``MfaRecoveryPendingResponse`` (202 shape) when four-eye on.
    - ``MfaRecoveryResponse`` (200 shape) when four-eye off (testing).
    """
    if _four_eye_required():
        return submit_recovery_request(
            db,
            actor_user_id=actor_user_id,
            actor_username=actor_username,
            target_org_id=target_org_id,
            target_user_id=target_user_id,
            body=body,
            ip=ip,
            ua=ua,
            request_id=request_id,
        )
    # Four-eye OFF: synchronous direct path (5.F.1.2 behaviour
    # preserved for testing/legacy environments).
    return _recover_user_mfa_directly(
        db,
        actor_user_id=actor_user_id,
        actor_username=actor_username,
        target_org_id=target_org_id,
        target_user_id=target_user_id,
        body=body,
        ip=ip,
        ua=ua,
        request_id=request_id,
    )


def _recover_user_mfa_directly(
    db: Session,
    *,
    actor_user_id: str,
    actor_username: str | None,
    target_org_id: str,
    target_user_id: str,
    body: MfaRecoveryRequestSchema,
    ip: str | None = None,
    ua: str | None = None,
    request_id: str | None = None,
) -> MfaRecoveryResponse:
    """Four-eye=OFF direct path. Same checks as submit + direct execute.
    NO row in mfa_recovery_requests is created."""
    # 1. Rate limit — for the OFF path we count successful executions
    # via auth_audit_log (the 5.F.1.2 logic, since there's no request row).
    cutoff_h = _now() - timedelta(seconds=3600)
    hourly = (
        db.query(AuthAuditLog)
        .filter(
            AuthAuditLog.actor_user_id == actor_user_id,
            AuthAuditLog.kind == audit_kinds.MFA_ADMIN_RECOVERED,
            AuthAuditLog.created_at >= cutoff_h,
        )
        .count()
    )
    cap_h = _hourly_cap()
    if hourly >= cap_h:
        raise RateLimited(window="hourly", cap=cap_h, observed=hourly)

    # 2. Step-up
    if not has_valid_step_up(db, user_id=actor_user_id, scope=STEP_UP_SCOPE):
        raise StepUpMissing("step_up_required_for_mfa_recovery")

    # 3. Target check + 4. force-disable + 5. atomic notification intent.
    target = get_by_id(db, target_user_id)
    if target is None or target.org_id != target_org_id:
        raise UserNotInTenant("user_not_in_tenant")

    result = admin_force_disable(
        db,
        target_user_id=target_user_id,
        actor_user_id=actor_user_id,
        ip=ip,
        ua=ua,
        commit=False,
    )

    timestamp = _now()
    outbox: MfaRecoveryNotificationOutbox | None = None
    if not body.skip_email_notification:
        subject, text_body = _build_email_body(
            target_user=target,
            actor_user_id=actor_user_id,
            actor_username=actor_username,
            justification=body.justification,
            ticket_id=body.ticket_id,
            timestamp=timestamp,
        )
        outbox = _stage_recovery_notification(
            db,
            recovery_request_id=None,
            org_id=target_org_id,
            target_user_id=target_user_id,
            recipient=target.email,
            subject=subject,
            text_body=text_body,
            idempotency_key=f"mfa-recovery-direct:{request_id or uuid.uuid4()}",
        )

    audit_record(
        db,
        kind=audit_kinds.MFA_ADMIN_RECOVERED,
        org_id=target_org_id,
        user_id=target_user_id,
        actor_user_id=actor_user_id,
        payload={
            "target_user_id": target_user_id,
            "previous_status": result["previous_status"],
            "actions_taken": result["actions_taken"] + (
                ["email_queued"] if not body.skip_email_notification else []
            ),
            "justification": body.justification,
            "ticket_id": body.ticket_id,
            "revoked_sessions": result["revoked_sessions"],
            "invalidated_codes": result["invalidated_codes"],
            "four_eye_required": False,
        },
        ip_address=ip,
        user_agent=ua,
        request_id=request_id,
        commit=False,
        strict=True,
    )
    db.commit()

    if outbox is not None:
        deliver_mfa_recovery_notification(outbox.id)

    return MfaRecoveryResponse(
        target_user_id=target_user_id,
        previous_status=result["previous_status"],
        actions_taken=result["actions_taken"] + (
            ["email_sent"] if not body.skip_email_notification else []
        ),
        revoked_sessions=result["revoked_sessions"],
        invalidated_codes=result["invalidated_codes"],
        audit_row_id=None,
        next_step_for_user=(
            "Log in with your password, change it when prompted, then "
            "re-enrol MFA via /v1/auth/mfa/enrol/start."
        ),
    )
