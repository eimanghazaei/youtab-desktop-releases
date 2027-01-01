"""Routes for the platform kill switch.

Endpoints
---------

``GET  /v1/superadmin/kill-switch/``
    Return the current state (armed / who / when / why).

``POST /v1/superadmin/kill-switch/arm``
    Arm the switch. Requires ``require_super_admin`` + a fresh
    step-up grant with scope ``kill_switch`` (which is registered in
    ``_HYBRID_SCOPES`` in ``step_up_models`` — the grant itself
    already re-verifies the operator's password on top of the OTP).

``POST /v1/superadmin/kill-switch/disarm``
    Same guards as ``arm``.

Every mutation writes:

* An ``AuthAuditLog`` row (kind ``kill_switch_armed`` /
  ``kill_switch_disarmed``) with a ``payload`` that carries the flip
  reason and the ``version`` before + after.
* An entry via ``write_audit_log`` (file-based operator log) so the
  event shows up in the incident-response feed even if the DB is
  unavailable to write to.

After the flip, ``invalidate_kill_switch_cache()`` is called so the
middleware picks up the new state on the very next request instead of
waiting for the 5-second TTL.

OWASP mapping
-------------

* A01 Broken Access Control — RBAC + step-up double-gate + hybrid
  password re-entry (already configured in ``_HYBRID_SCOPES``).
* A05 Security Misconfiguration — the DB CHECK constraints
  ``ck_kill_switch_single_row`` and ``ck_kill_switch_armed_audited``
  make it impossible to end up in an unaudited armed state at the
  storage layer.
* A09 Logging Failures — every arm + every disarm + every rejection
  writes to both the DB audit log and the file audit log.
"""

from __future__ import annotations

from datetime import UTC
from typing import Any

from app.auth import audit
from app.auth.dependencies import require_super_admin
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_KILL_SWITCH
from app.db.database import SessionLocal
from app.db.kill_switch_models import KILL_SWITCH_ROW_ID, PlatformKillSwitch
from app.db.user_models import PLATFORM_TENANT_ID, User
from app.logging.audit import write_audit_log
from app.security.kill_switch_middleware import invalidate_kill_switch_cache
from app.superadmin.kill_switch_schemas import ArmRequest, KillSwitchState
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/superadmin/kill-switch", tags=["superadmin"])


# Audit kinds — mirrored in docs/security/OWASP_TOP_10_MAPPING.md.
AUDIT_KIND_ARMED = "kill_switch_armed"
AUDIT_KIND_DISARMED = "kill_switch_disarmed"


def _request_ctx(request: Request) -> dict[str, Any]:
    return {
        "ip": (request.client.host if request.client else None),
        "ua": request.headers.get("user-agent"),
        "request_id": request.headers.get("x-request-id"),
    }


def _load_row(db: Session, for_update: bool = False) -> PlatformKillSwitch:
    q = db.query(PlatformKillSwitch).filter(PlatformKillSwitch.id == KILL_SWITCH_ROW_ID)
    if for_update:
        q = q.with_for_update()
    row = q.one_or_none()
    if row is None:
        # Migration 0040 seeds this row; if it's missing something is
        # very wrong. We return a 500 rather than silently pretending
        # the switch is disarmed.
        raise HTTPException(
            status_code=500,
            detail={
                "code": "kill_switch_row_missing",
                "message": (
                    "Kill switch singleton row is absent — check "
                    "migration 0040_platform_kill_switch."
                ),
            },
        )
    return row


def _serialise(row: PlatformKillSwitch) -> KillSwitchState:
    return KillSwitchState(
        armed=bool(row.armed),
        armed_at=row.armed_at.isoformat() if row.armed_at else None,
        armed_by=row.armed_by,
        armed_by_username=row.armed_by_username,
        reason=row.reason,
        version=int(row.version),
        updated_at=(row.updated_at.isoformat() if row.updated_at else ""),
    )


@router.get("/", response_model=KillSwitchState)
async def get_state(
    _actor=Depends(require_super_admin()),
) -> KillSwitchState:
    """Read the current kill switch state.

    Any super_admin can read; no step-up required. This is the
    Owner Console's landing call for the ★ Owner Only → Kill Switch
    view.
    """
    db: Session = SessionLocal()
    try:
        return _serialise(_load_row(db))
    finally:
        db.close()


@router.post(
    "/arm",
    response_model=KillSwitchState,
    dependencies=[Depends(require_step_up(SCOPE_KILL_SWITCH))],
)
async def arm(
    body: ArmRequest,
    request: Request,
    actor=Depends(require_super_admin()),
) -> KillSwitchState:
    """Arm the kill switch — freeze the platform in read-only mode.

    Idempotent: arming an already-armed switch returns the current
    state and does not double-audit. This matches the operator's
    mental model ("the switch is on"). If the operator wants to
    UPDATE the ``reason`` on an already-armed switch, they should
    disarm and re-arm.
    """
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        row = _load_row(db, for_update=True)
        # Idempotency short-circuit.
        if row.armed:
            return _serialise(row)

        # Resolve caller username (audit continuity — see model docs).
        caller_username = None
        u = db.query(User).filter(User.id == actor["user_id"]).one_or_none()
        if u is not None:
            caller_username = u.username

        # Apply the flip.
        row.armed = True
        row.armed_at = _now()
        row.armed_by = actor["user_id"]
        row.armed_by_username = caller_username
        row.reason = body.reason
        row.version = int(row.version) + 1

        # Audit — DB.
        audit.record(
            db,
            kind=AUDIT_KIND_ARMED,
            org_id=actor.get("tenant_id") or PLATFORM_TENANT_ID,
            user_id=actor["user_id"],
            actor_user_id=actor["user_id"],
            payload={
                "reason": body.reason,
                "version": int(row.version),
                "armed_by_username": caller_username,
            },
            ip_address=ctx.get("ip"),
            user_agent=ctx.get("ua"),
            request_id=ctx.get("request_id"),
            commit=False,
        )

        db.commit()
        db.refresh(row)

        # Audit — file (independent path, in case DB fails later).
        write_audit_log(
            AUDIT_KIND_ARMED,
            actor["user_id"],
            {
                "reason": body.reason,
                "version": int(row.version),
                "ip": ctx.get("ip"),
                "actor_username": caller_username,
            },
        )

        # Force the middleware cache to pick up the new state on the
        # next request instead of waiting up to the 5-second TTL.
        invalidate_kill_switch_cache()

        return _serialise(row)
    finally:
        db.close()


@router.post(
    "/disarm",
    response_model=KillSwitchState,
    dependencies=[Depends(require_step_up(SCOPE_KILL_SWITCH))],
)
async def disarm(
    request: Request,
    actor=Depends(require_super_admin()),
) -> KillSwitchState:
    """Disarm the kill switch — restore normal mutating traffic."""
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        row = _load_row(db, for_update=True)
        # Idempotency short-circuit.
        if not row.armed:
            return _serialise(row)

        # Preserve the pre-flip audit context.
        previous_reason = row.reason
        previous_armed_by = row.armed_by

        row.armed = False
        row.armed_at = None
        row.armed_by = None
        row.armed_by_username = None
        row.reason = None
        row.version = int(row.version) + 1

        # Resolve caller username (for the disarm audit row).
        caller_username = None
        u = db.query(User).filter(User.id == actor["user_id"]).one_or_none()
        if u is not None:
            caller_username = u.username

        audit.record(
            db,
            kind=AUDIT_KIND_DISARMED,
            org_id=actor.get("tenant_id") or PLATFORM_TENANT_ID,
            user_id=actor["user_id"],
            actor_user_id=actor["user_id"],
            payload={
                "previous_reason": previous_reason,
                "previous_armed_by": previous_armed_by,
                "version": int(row.version),
                "disarmed_by_username": caller_username,
            },
            ip_address=ctx.get("ip"),
            user_agent=ctx.get("ua"),
            request_id=ctx.get("request_id"),
            commit=False,
        )

        db.commit()
        db.refresh(row)

        write_audit_log(
            AUDIT_KIND_DISARMED,
            actor["user_id"],
            {
                "previous_reason": previous_reason,
                "version": int(row.version),
                "ip": ctx.get("ip"),
                "actor_username": caller_username,
            },
        )

        invalidate_kill_switch_cache()

        return _serialise(row)
    finally:
        db.close()


def _now():
    """Timezone-aware UTC "now" — kept as a helper so tests can patch it."""
    from datetime import datetime

    return datetime.now(UTC)


__all__ = ["router"]
