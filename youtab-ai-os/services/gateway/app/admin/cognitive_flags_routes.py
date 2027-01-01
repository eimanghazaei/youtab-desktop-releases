"""Phase 6.0 Commit 6.0.9 — admin PATCH endpoint for per-tenant
cognitive feature flags.

Mirrors the 5.F.1.4.c ``webauthn_policy_change`` PATCH pattern exactly
(operator-locked at Phase 6.0 design doc §7). Four independent gates
enforce the flag flip:

1. **RBAC.** ``super_admin`` only. The PATCH endpoint is registered
   under :func:`require_super_admin` so non-super_admin actors get
   403 at the dependency layer.

2. **Step-up.** Fresh ``cognitive_flag_change`` step-up grant required.
   A stolen JWT alone cannot flip a flag without recent MFA re-proof.

3. **SELECT ... FOR UPDATE.** The ``cognitive_layer_flags`` row is
   row-locked in the SAME transaction as the update. Concurrent
   modification race is closed at the DB layer.

4. **Audit.** Every successful flip emits :data:`COGNITIVE_FLAG_CHANGE`.
   Every refusal emits :data:`COGNITIVE_FLAG_CHANGE_REJECTED` with a
   ``failure_class`` payload. Dashboards alert on rejection spikes.

The endpoint deliberately upserts: if the ``(tenant_id, flag_name)``
row does not exist, it is created at first flip. Missing rows always
mean default-false per Phase 6.0.1 contract, so the upsert preserves
that invariant.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from app.admin.safety_controls import audit_kinds
from app.auth import audit
from app.auth.dependencies import get_current_user, require_super_admin
from app.auth.mfa_service import has_valid_step_up
from app.cognitive.feature_flags import invalidate_cache
from app.cognitive.flags_registry import KNOWN_FLAG_NAMES
from app.db.cognitive_models import CognitiveLayerFlag
from app.db.database import SessionLocal
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step-up scope constant — used by the gateway grant-mint flow + this
# endpoint's grant-check flow. Keeping it as a module constant means a
# typo on either side fails at import time, not at runtime.
# ---------------------------------------------------------------------------


STEP_UP_SCOPE_COGNITIVE_FLAG_CHANGE: str = "cognitive_flag_change"
"""Step-up scope required for PATCH /v1/admin/cognitive/flags/...
Granted via the TOTP / WebAuthn step-up flow with the standard
:data:`STEP_UP_TTL_SECONDS` validity window."""


# ---------------------------------------------------------------------------
# Request / response shapes.
# ---------------------------------------------------------------------------


class CognitiveFlagPatchRequest(BaseModel):
    """Request body for PATCH ``/v1/admin/cognitive/flags/{flag_name}``."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=1, max_length=64)
    enabled: bool
    reason: str = Field(
        ...,
        min_length=8,
        max_length=512,
        description=(
            "Operator-recorded change reason. Required + min 8 chars "
            "to discourage placeholder reasons."
        ),
    )


class CognitiveFlagPatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    flag_name: str
    enabled: bool
    old_value: bool


# ---------------------------------------------------------------------------
# Router.
# ---------------------------------------------------------------------------


router = APIRouter(
    prefix="/v1/admin/cognitive",
    tags=["admin-cognitive"],
)


def _db() -> Iterator[Session]:
    """Session dependency mirror of the existing pattern."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def _request_ctx(request: Request) -> dict[str, Any]:
    return {
        "ip": request.client.host if request.client else None,
        "ua": request.headers.get("user-agent"),
        "request_id": request.headers.get("x-request-id"),
    }


@router.patch(
    "/flags/{flag_name}",
    response_model=CognitiveFlagPatchResponse,
    dependencies=[Depends(require_super_admin())],
)
def patch_cognitive_flag(
    flag_name: str,
    body: CognitiveFlagPatchRequest,
    request: Request,
    actor: dict = Depends(get_current_user),
    db: Session = Depends(_db),
) -> CognitiveFlagPatchResponse:
    """Flip a per-tenant cognitive feature flag.

    See module docstring for the four-gate enforcement model. Returns
    409 on concurrent modification, 404 on unknown flag, 403 on
    missing step-up grant.
    """
    ctx = _request_ctx(request)

    # ----- Pre-check: flag_name must be known. -----
    if flag_name not in KNOWN_FLAG_NAMES:
        _audit_rejected(
            db,
            actor=actor,
            ctx=ctx,
            tenant_id=body.tenant_id,
            flag_name=flag_name,
            attempted_value=body.enabled,
            failure_class="flag_name_unknown",
        )
        db.commit()
        raise HTTPException(
            status_code=404,
            detail={
                "code": "cognitive_flag_name_unknown",
                "message": (
                    f"flag_name {flag_name!r} is not in the cognitive "
                    f"feature flag registry. Use one of the 13 names "
                    f"in app.cognitive.flags_registry.KNOWN_FLAG_NAMES."
                ),
            },
        )

    # ----- Gate 2: fresh step-up grant for the cognitive_flag_change scope. -----
    if not has_valid_step_up(
        db,
        user_id=actor["user_id"],
        scope=STEP_UP_SCOPE_COGNITIVE_FLAG_CHANGE,
    ):
        _audit_rejected(
            db,
            actor=actor,
            ctx=ctx,
            tenant_id=body.tenant_id,
            flag_name=flag_name,
            attempted_value=body.enabled,
            failure_class="step_up_required",
        )
        db.commit()
        raise HTTPException(
            status_code=403,
            detail={
                "code": "cognitive_flag_change_requires_step_up",
                "message": (
                    "Cognitive flag PATCH requires a fresh step-up "
                    f"grant for scope {STEP_UP_SCOPE_COGNITIVE_FLAG_CHANGE!r}. "
                    "Obtain one via the TOTP / WebAuthn step-up flow."
                ),
                "required_scope": STEP_UP_SCOPE_COGNITIVE_FLAG_CHANGE,
            },
        )

    # ----- Gate 3: SELECT ... FOR UPDATE the existing row OR insert + lock. -----
    #
    # We always run the SELECT first. If the row exists, we lock it in
    # this transaction. If the row does not exist, we INSERT then
    # re-SELECT under FOR UPDATE so concurrent inserts on the same
    # (tenant_id, flag_name) primary key contend at the DB layer (PG
    # rejects duplicate primary keys; the loser sees IntegrityError
    # and we surface it as 409).
    row = db.execute(
        select(CognitiveLayerFlag)
        .where(CognitiveLayerFlag.tenant_id == body.tenant_id)
        .where(CognitiveLayerFlag.flag_name == flag_name)
        .with_for_update()
    ).scalar_one_or_none()

    if row is None:
        row = CognitiveLayerFlag(
            tenant_id=body.tenant_id,
            flag_name=flag_name,
            enabled=False,
        )
        db.add(row)
        try:
            db.flush()
        except Exception as exc:  # pragma: no cover — concurrent insert race
            db.rollback()
            _audit_rejected(
                db,
                actor=actor,
                ctx=ctx,
                tenant_id=body.tenant_id,
                flag_name=flag_name,
                attempted_value=body.enabled,
                failure_class="concurrent_modification",
            )
            db.commit()
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "cognitive_flag_change_concurrent_modification",
                    "message": str(exc),
                },
            ) from exc
        # Re-SELECT under FOR UPDATE so the new row is locked in this
        # transaction too.
        row = db.execute(
            select(CognitiveLayerFlag)
            .where(CognitiveLayerFlag.tenant_id == body.tenant_id)
            .where(CognitiveLayerFlag.flag_name == flag_name)
            .with_for_update()
        ).scalar_one()

    old_value = bool(row.enabled)

    # ----- Apply the update + Gate 4: audit-in-same-transaction. -----
    row.enabled = body.enabled
    row.updated_by_user_id = actor["user_id"]

    audit.record(
        db,
        kind=audit_kinds.COGNITIVE_FLAG_CHANGE,
        org_id=actor.get("org_id") or "_system_",
        user_id=None,
        actor_user_id=actor["user_id"],
        payload={
            "tenant_id": body.tenant_id,
            "flag_name": flag_name,
            "old_value": old_value,
            "new_value": body.enabled,
            "reason": body.reason,
        },
        ip_address=ctx["ip"],
        user_agent=ctx["ua"],
        request_id=ctx.get("request_id"),
        commit=False,
    )
    db.commit()

    # Invalidate the in-process cache for this tenant so subsequent
    # is_flag_enabled() calls see the new value immediately.
    invalidate_cache(body.tenant_id)

    log.info(
        "cognitive_flag_change tenant=%s flag=%s %s->%s actor=%s",
        body.tenant_id,
        flag_name,
        old_value,
        body.enabled,
        actor["user_id"],
    )

    return CognitiveFlagPatchResponse(
        tenant_id=body.tenant_id,
        flag_name=flag_name,
        enabled=body.enabled,
        old_value=old_value,
    )


# ---------------------------------------------------------------------------
# Audit helper for rejection paths.
# ---------------------------------------------------------------------------


def _audit_rejected(
    db: Session,
    *,
    actor: dict[str, Any],
    ctx: dict[str, Any],
    tenant_id: str,
    flag_name: str,
    attempted_value: bool,
    failure_class: str,
) -> None:
    """Emit COGNITIVE_FLAG_CHANGE_REJECTED with structured payload.

    Caller is responsible for the ``db.commit()`` afterward — we leave
    it uncommitted so the caller can batch with other rollback work.
    """
    audit.record(
        db,
        kind=audit_kinds.COGNITIVE_FLAG_CHANGE_REJECTED,
        org_id=actor.get("org_id") or "_system_",
        user_id=None,
        actor_user_id=actor.get("user_id"),
        payload={
            "tenant_id": tenant_id,
            "flag_name": flag_name,
            "attempted_value": attempted_value,
            "failure_class": failure_class,
        },
        ip_address=ctx.get("ip"),
        user_agent=ctx.get("ua"),
        request_id=ctx.get("request_id"),
        commit=False,
    )


__all__ = [
    "CognitiveFlagPatchRequest",
    "CognitiveFlagPatchResponse",
    "STEP_UP_SCOPE_COGNITIVE_FLAG_CHANGE",
    "patch_cognitive_flag",
    "router",
]
