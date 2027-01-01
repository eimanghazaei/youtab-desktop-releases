"""Phase 5.F — service layer for admin safety controls.

Pure functions (parameterised by a SQLAlchemy Session); the route layer
in :mod:`app.admin.safety_controls.routes` owns HTTP concerns (status
codes, headers, exception mapping). This split makes the service
unit-testable without spinning up FastAPI.

Single-writer invariant (design doc §6 #1): these are the ONLY functions
that mutate ``voice_preferences.production_safety_strict`` and
``voice_preferences.jurisdiction_override``. A CI grep guards it.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Any

from app.admin.safety_controls import audit_kinds
from app.auth.audit import record as audit_record
from app.db.user_models import AuthAuditLog
from app.db.voice_preferences_models import VoicePreference
from app.voice.jurisdictions import is_jurisdiction_override_allowed
from sqlalchemy.orm import Session

# ---------------------------------------------------------------------------
# Exception types — mapped to RFC 7807 problem details at the route layer.
# ---------------------------------------------------------------------------


class SafetyControlsError(RuntimeError):
    """Base for service-layer rejections."""


class PreconditionFailed(SafetyControlsError):
    """If-Match etag did not match the stored row. Maps to HTTP 412."""


class JurisdictionNotAllowed(SafetyControlsError):
    """jurisdiction_override value is not in _REGIME_BY_COUNTRY. Maps to 422."""


class StrictRelaxationBlocked(SafetyControlsError):
    """Attempting to flip safety_strict true→false without satisfying
    the strict-monotonicity invariant (§6 #4). Maps to 409."""


# ---------------------------------------------------------------------------
# View / etag helpers.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SafetyControlsSnapshot:
    """Internal representation of the current state for one tenant."""

    org_id: str
    safety_strict: bool
    jurisdiction_override: str | None
    etag: str
    updated_at: str | None
    row_exists: bool


def _compute_etag(row: VoicePreference | None) -> str:
    """sha256 of updated_at ISO-string. Stable hash, no entropy needed.

    When no row exists yet, the etag is a fixed sentinel so the first
    PATCH that creates the row can still send a valid If-Match.
    """
    if row is None or row.updated_at is None:
        material = "absent"
    else:
        material = row.updated_at.isoformat()
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _tenant_row(db: Session, org_id: str) -> VoicePreference | None:
    """Tenant-scope row (user_id IS NULL). Returns None if absent."""
    return (
        db.query(VoicePreference)
        .filter(
            VoicePreference.tenant_id == org_id,
            VoicePreference.user_id.is_(None),
        )
        .first()
    )


def read_safety_controls(db: Session, *, org_id: str) -> SafetyControlsSnapshot:
    """Read the current state for a tenant. Synthesises a default
    snapshot when no row exists yet."""
    row = _tenant_row(db, org_id)
    return SafetyControlsSnapshot(
        org_id=org_id,
        safety_strict=bool(
            getattr(row, "production_safety_strict", False) if row else False
        ),
        jurisdiction_override=(
            getattr(row, "jurisdiction_override", None) if row else None
        ),
        etag=_compute_etag(row),
        updated_at=(row.updated_at.isoformat() if row and row.updated_at else None),
        row_exists=row is not None,
    )


def _snapshot_from_row(org_id: str, row: VoicePreference) -> SafetyControlsSnapshot:
    return SafetyControlsSnapshot(
        org_id=org_id,
        safety_strict=bool(getattr(row, "production_safety_strict", False)),
        jurisdiction_override=getattr(row, "jurisdiction_override", None),
        etag=_compute_etag(row),
        updated_at=row.updated_at.isoformat() if row.updated_at else None,
        row_exists=True,
    )


# ---------------------------------------------------------------------------
# PATCH — the single mutation path.
# ---------------------------------------------------------------------------


def patch_safety_controls(
    db: Session,
    *,
    org_id: str,
    actor_user_id: str,
    if_match: str,
    safety_strict: bool | None,
    jurisdiction_override: str | None,
    jurisdiction_override_explicit: bool,
    justification: str,
    ticket_id: str | None = None,
    ip_address: str | None = None,
    user_agent: str | None = None,
    request_id: str | None = None,
) -> SafetyControlsSnapshot:
    """Atomically update the two columns + write an audit row.

    ``jurisdiction_override_explicit`` is True iff the caller sent the
    ``jurisdiction_override`` field in the request body (regardless of
    whether the value is None). This lets us distinguish "clear the
    override" (explicit None) from "leave alone" (field omitted).

    Raises:
      PreconditionFailed: if ``if_match`` ≠ current etag.
      JurisdictionNotAllowed: if ``jurisdiction_override`` is a value
        not on the allow-list.
      StrictRelaxationBlocked: if attempting safety_strict True→False
        without acceptable conditions (§6 #4).
    """
    row = _tenant_row(db, org_id)
    current_etag = _compute_etag(row)
    if if_match != current_etag:
        # Audit the rejection — visibility into replay / lost-update attempts.
        audit_record(
            db,
            kind=audit_kinds.SAFETY_CONTROLS_PATCH_REJECTED,
            org_id=org_id,
            actor_user_id=actor_user_id,
            payload={
                "reason": "precondition_failed",
                "expected_etag": current_etag,
                "received_etag": if_match,
            },
            ip_address=ip_address,
            user_agent=user_agent,
            request_id=request_id,
            commit=True,
        )
        raise PreconditionFailed("If-Match etag did not match")

    # Validate jurisdiction_override against the allow-list.
    if jurisdiction_override_explicit and not is_jurisdiction_override_allowed(
        jurisdiction_override
    ):
        audit_record(
            db,
            kind=audit_kinds.SAFETY_CONTROLS_PATCH_REJECTED,
            org_id=org_id,
            actor_user_id=actor_user_id,
            payload={
                "reason": "jurisdiction_not_allowed",
                "attempted": jurisdiction_override,
            },
            ip_address=ip_address,
            user_agent=user_agent,
            request_id=request_id,
            commit=True,
        )
        raise JurisdictionNotAllowed(
            f"jurisdiction_override={jurisdiction_override!r} not in allow-list"
        )

    # Compute the "previous" snapshot for audit.
    prev_strict = bool(getattr(row, "production_safety_strict", False)) if row else False
    prev_override = getattr(row, "jurisdiction_override", None) if row else None

    next_strict = safety_strict if safety_strict is not None else prev_strict
    next_override = (
        jurisdiction_override if jurisdiction_override_explicit else prev_override
    )

    # Strict-monotonicity check (§6 #4): true→false requires non-empty
    # justification (already enforced by Pydantic min_length, but we
    # re-assert here for defence in depth).
    if prev_strict and not next_strict:
        if not justification or len(justification.strip()) < 12:
            audit_record(
                db,
                kind=audit_kinds.SAFETY_CONTROLS_PATCH_REJECTED,
                org_id=org_id,
                actor_user_id=actor_user_id,
                payload={
                    "reason": "strict_relaxation_insufficient_justification",
                },
                ip_address=ip_address,
                user_agent=user_agent,
                request_id=request_id,
                commit=True,
            )
            raise StrictRelaxationBlocked(
                "Relaxing safety_strict requires a substantive justification"
            )

    # Fields-changed summary for audit clarity (skip the audit-write +
    # row-touch if nothing actually changes).
    fields_changed = []
    if next_strict != prev_strict:
        fields_changed.append("safety_strict")
    if next_override != prev_override:
        fields_changed.append("jurisdiction_override")

    if not fields_changed:
        # No-op PATCH — still return the current snapshot, no audit row.
        return read_safety_controls(db, org_id=org_id)

    # Upsert the row.
    if row is None:
        row = VoicePreference(
            id=str(uuid.uuid4()),
            tenant_id=org_id,
            user_id=None,
            record_calls_enabled=True,
            consent_mode="prompt",
            production_safety_strict=next_strict,
            jurisdiction_override=next_override,
            updated_by_user_id=actor_user_id,
        )
        db.add(row)
    else:
        row.production_safety_strict = next_strict
        row.jurisdiction_override = next_override
        row.updated_by_user_id = actor_user_id

    # Stage the audit row in the same transaction.
    audit_record(
        db,
        kind=audit_kinds.SAFETY_CONTROLS_CHANGED,
        org_id=org_id,
        actor_user_id=actor_user_id,
        payload={
            "previous": {
                "safety_strict": prev_strict,
                "jurisdiction_override": prev_override,
            },
            "next": {
                "safety_strict": next_strict,
                "jurisdiction_override": next_override,
            },
            "fields_changed": fields_changed,
            "justification": justification,
            "ticket_id": ticket_id,
        },
        ip_address=ip_address,
        user_agent=user_agent,
        request_id=request_id,
        commit=False,  # flush both rows atomically
    )

    db.commit()
    db.refresh(row)

    return _snapshot_from_row(org_id, row)


# ---------------------------------------------------------------------------
# History — read-side query against auth_audit_log.
# ---------------------------------------------------------------------------


def list_history(
    db: Session,
    *,
    org_id: str,
    limit: int = 50,
    before_id: int | None = None,
) -> list[dict[str, Any]]:
    """Return audit rows for this org where kind is one of the 5.F kinds.

    Newest first, capped at ``limit`` (max 200). ``before_id`` is a
    cursor for pagination.
    """
    limit = max(1, min(int(limit), 200))
    kinds = (
        # Phase 5.F admin safety controls
        audit_kinds.SAFETY_CONTROLS_CHANGED,
        audit_kinds.SAFETY_CONTROLS_PATCH_REJECTED,
        audit_kinds.SAFETY_STRICT_ENFORCEMENT_BLOCK,
        # Phase 5.F.1.2 admin MFA recovery (5.F.1.2 + 5.F.1.4.a extensions)
        audit_kinds.MFA_ADMIN_RECOVERED,
        audit_kinds.MFA_ADMIN_RECOVERY_RATE_LIMITED,
        audit_kinds.MFA_ADMIN_RECOVERY_EMAIL_FAILED,
        audit_kinds.MFA_ADMIN_RECOVERY_STEP_UP_MISSING,
        # Phase 5.F.1.3 dual-control / four-eye approval
        audit_kinds.MFA_ADMIN_RECOVERY_REQUESTED,
        audit_kinds.MFA_ADMIN_RECOVERY_APPROVED,
        audit_kinds.MFA_ADMIN_RECOVERY_DENIED,
        audit_kinds.MFA_ADMIN_RECOVERY_EXPIRED,
        audit_kinds.MFA_ADMIN_RECOVERY_SELF_APPROVAL_BLOCKED,
        audit_kinds.MFA_ADMIN_RECOVERY_ALREADY_RESOLVED,
        audit_kinds.MFA_ADMIN_RECOVERY_TARGET_MISMATCH,
        # Phase 5.F.1.4.a denial/expiry notifications
        audit_kinds.MFA_ADMIN_RECOVERY_NOTIFICATION_FAILED,
        # Phase 5.F.1.4.b super_admin IP allow-list
        audit_kinds.ADMIN_IP_ALLOWLIST_BLOCKED,
        audit_kinds.ADMIN_IP_ALLOWLIST_ALLOWED,
        audit_kinds.ADMIN_IP_ALLOWLIST_BOOTSTRAP_USED,
        audit_kinds.ADMIN_IP_ALLOWLIST_LOCALHOST_BYPASS,
        audit_kinds.ADMIN_IP_ALLOWLIST_ENFORCEMENT_DISABLED,
        audit_kinds.ADMIN_IP_ALLOWLIST_ENTRY_ADDED,
        audit_kinds.ADMIN_IP_ALLOWLIST_ENTRY_DISABLED,
        audit_kinds.ADMIN_IP_ALLOWLIST_ENTRY_EXPIRED,
        audit_kinds.ADMIN_IP_ALLOWLIST_LAST_ENTRY_EXPIRY_SKIPPED,
        # Phase 5.F.1.4.c WebAuthn / hardware-token step-up (Commit 1
        # ships the constants; emission lands in Commits 2/3).
        audit_kinds.WEBAUTHN_CREDENTIAL_REGISTERED,
        audit_kinds.WEBAUTHN_CREDENTIAL_REGISTRATION_FAILED,
        audit_kinds.WEBAUTHN_CREDENTIAL_DISABLED,
        audit_kinds.WEBAUTHN_STEP_UP_GRANTED,
        audit_kinds.WEBAUTHN_STEP_UP_FAILED,
        audit_kinds.WEBAUTHN_COUNTER_ROLLBACK_DETECTED,
        audit_kinds.WEBAUTHN_ORIGIN_REJECTED,
        audit_kinds.WEBAUTHN_RP_ID_MISMATCH,
        audit_kinds.WEBAUTHN_CHALLENGE_EXPIRED,
        audit_kinds.WEBAUTHN_CHALLENGE_REPLAY_BLOCKED,
        # Phase 5.F.1.4.c Commit 3a — TOTP refused by webauthn_policy=required.
        audit_kinds.MFA_STEP_UP_REFUSED_WEBAUTHN_REQUIRED,
        # Phase 5.F.1.4.c Commit 3b — webauthn_policy admin PATCH events.
        audit_kinds.WEBAUTHN_POLICY_CHANGED,
        audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED,
        # Phase 5.G.1 — Regional SMS providers (foundation; all 4 sub-phases share).
        audit_kinds.SMS_PROVIDER_CONFIGURED,
        audit_kinds.SMS_PROVIDER_SEND,
        audit_kinds.SMS_PROVIDER_SEND_FAILED,
        audit_kinds.SMS_PROVIDER_AUTH_FAILURE,
        audit_kinds.SMS_PROVIDER_COST_CAP_HIT,
        audit_kinds.SMS_DESTINATION_PREFIX_FLAGGED,
        audit_kinds.SMS_DESTINATION_VELOCITY_ANOMALY,
        audit_kinds.SMS_NO_ELIGIBLE_CHANNEL,
    )
    q = db.query(AuthAuditLog).filter(
        AuthAuditLog.org_id == org_id,
        AuthAuditLog.kind.in_(kinds),
    )
    if before_id is not None:
        q = q.filter(AuthAuditLog.id < int(before_id))
    rows = q.order_by(AuthAuditLog.id.desc()).limit(limit).all()
    return [_serialise_audit(r) for r in rows]


def _serialise_audit(row: AuthAuditLog) -> dict[str, Any]:
    payload: dict[str, Any] | None
    try:
        payload = json.loads(row.payload) if row.payload else None
    except (TypeError, ValueError):
        payload = {"_raw": row.payload}
    return {
        "id": row.id,
        "kind": row.kind,
        "actor_user_id": row.actor_user_id,
        "payload": payload,
        "ip_address": row.ip_address,
        "user_agent": row.user_agent,
        "request_id": row.request_id,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }
