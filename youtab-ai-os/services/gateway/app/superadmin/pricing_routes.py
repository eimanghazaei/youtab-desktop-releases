"""Routes for Owner-tier plan pricing control.

Endpoints
---------

``GET  /v1/superadmin/pricing/``
    List every plan with its monthly + annual price, the count of
    active subscriptions, and the last-price-change audit trail
    (who + when).

``PATCH /v1/superadmin/pricing/{plan_id}``
    Update ``price_monthly`` and/or ``price_annual`` on one plan.
    Requires ``require_super_admin`` + a fresh step-up grant with
    scope ``pricing``. NOT hybrid — the step-up is OTP-only (see
    ``_HYBRID_SCOPES`` in ``step_up_models`` which lists only
    ``hard_delete`` and ``kill_switch``).

Every mutation writes:

* An ``AuthAuditLog`` row (kind ``pricing_updated``) with before /
  after values and the plan id.
* A file-based ``write_audit_log`` entry as a second-line log so the
  event surfaces even if the DB is unavailable to write to.

OWASP mapping
-------------

* A01 Broken Access Control — RBAC (``super_admin``) + step-up
  double-gate.
* A05 Security Misconfiguration — validation lives at the Pydantic
  schema edge (``ge=0`` on both integer fields).
* A09 Logging Failures — every change is dual-logged.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from app.auth import audit
from app.auth.dependencies import require_super_admin
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_PRICING
from app.db.database import SessionLocal
from app.db.plan_models import Plan
from app.db.subscription_models import Subscription
from app.db.user_models import PLATFORM_TENANT_ID, User
from app.logging.audit import write_audit_log
from app.superadmin.pricing_schemas import PatchPricingRequest, PlanOut
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import func
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/superadmin/pricing", tags=["superadmin"])

AUDIT_KIND_PRICING_UPDATED = "pricing_updated"


def _request_ctx(request: Request) -> dict[str, Any]:
    return {
        "ip": (request.client.host if request.client else None),
        "ua": request.headers.get("user-agent"),
        "request_id": request.headers.get("x-request-id"),
    }


def _now() -> datetime:
    return datetime.now(UTC)


def _count_active_subs(db: Session, plan_id: str) -> int:
    """Cheap count of active subscriptions per plan.

    The ``subscriptions.plan_id`` column is indexed (see
    ``services/gateway/app/db/subscription_models.py``), so this stays
    O(active-rows-for-plan). Called once per plan on the list endpoint
    — a plan catalogue is small (single digits) so N calls are fine.
    """
    return (
        db.query(func.count(Subscription.id))
        .filter(Subscription.plan_id == plan_id, Subscription.active.is_(True))
        .scalar()
        or 0
    )


def _serialise(db: Session, row: Plan) -> PlanOut:
    return PlanOut(
        id=row.id,
        product_id=row.product_id,
        name=row.name,
        price_monthly=row.price_monthly,
        price_annual=row.price_annual,
        active=bool(row.active),
        active_subscriptions=_count_active_subs(db, row.id),
        last_price_change_at=(
            row.last_price_change_at.isoformat() if row.last_price_change_at else None
        ),
        last_price_change_by=row.last_price_change_by,
        # Migration 0042 display fields.
        original_price_monthly=row.original_price_monthly,
        original_price_annual=row.original_price_annual,
        display_name=row.display_name,
        features=(list(row.features) if row.features else None),
        cta_label=row.cta_label,
        cta_link=row.cta_link,
        period_label=row.period_label,
        display_order=(int(row.display_order) if row.display_order is not None else None),
        highlighted=bool(row.highlighted),
    )


@router.get("/", response_model=list[PlanOut])
async def list_pricing(_actor=Depends(require_super_admin())) -> list[PlanOut]:
    """List every plan with price + audit trail. Read-only, no step-up."""
    db: Session = SessionLocal()
    try:
        rows = db.query(Plan).order_by(Plan.product_id.asc(), Plan.name.asc()).all()
        return [_serialise(db, r) for r in rows]
    finally:
        db.close()


@router.patch(
    "/{plan_id}",
    response_model=PlanOut,
    dependencies=[Depends(require_step_up(SCOPE_PRICING))],
)
async def update_pricing(
    plan_id: str,
    body: PatchPricingRequest,
    request: Request,
    actor=Depends(require_super_admin()),
) -> PlanOut:
    """Update ``price_monthly`` and/or ``price_annual`` on one plan.

    * At least one of the two fields must be supplied — otherwise the
      route returns 400 ``no_field_supplied`` (rather than silently
      writing a no-op audit row).
    * Idempotency: if both supplied values match the current row, we
      still bump the audit trail (who + when) — that matches the
      operator's mental model ("I confirmed the price today").
    """
    # Every field on PatchPricingRequest is optional; abort if the
    # caller didn't set any of them (silent no-op is a footgun).
    supplied = body.model_dump(exclude_none=True)
    if not supplied:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "no_field_supplied",
                "message": "Supply at least one field to update.",
            },
        )

    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        row = db.query(Plan).filter(Plan.id == plan_id).with_for_update().one_or_none()
        if row is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "plan_not_found", "message": f"Plan {plan_id!r} not found."},
            )

        # Snapshot every editable field for the audit payload. Order
        # matches PatchPricingRequest so diffs read left-to-right in
        # the same order the operator saw them in the UI.
        audited_fields = (
            "price_monthly",
            "price_annual",
            "original_price_monthly",
            "original_price_annual",
            "display_name",
            "features",
            "cta_label",
            "cta_link",
            "period_label",
            "display_order",
            "highlighted",
            "active",
        )

        def _snapshot() -> dict[str, Any]:
            snap: dict[str, Any] = {}
            for f in audited_fields:
                val = getattr(row, f, None)
                if val is None:
                    snap[f] = None
                elif isinstance(val, list):
                    snap[f] = list(val)
                elif isinstance(val, int | bool | str):
                    snap[f] = val
                else:
                    snap[f] = str(val)
            return snap

        before = _snapshot()

        # Apply every field the operator explicitly set.
        for f in audited_fields:
            if f in supplied:
                setattr(row, f, supplied[f])

        row.last_price_change_at = _now()
        row.last_price_change_by = actor["user_id"]

        # Look up caller username for audit continuity.
        caller_username = None
        u = db.query(User).filter(User.id == actor["user_id"]).one_or_none()
        if u is not None:
            caller_username = u.username

        after = _snapshot()

        # DB audit — same transaction as the row update.
        audit.record(
            db,
            kind=AUDIT_KIND_PRICING_UPDATED,
            org_id=actor.get("tenant_id") or PLATFORM_TENANT_ID,
            user_id=actor["user_id"],
            actor_user_id=actor["user_id"],
            payload={
                "plan_id": plan_id,
                "plan_name": row.name,
                "before": before,
                "after": after,
                "actor_username": caller_username,
            },
            ip_address=ctx.get("ip"),
            user_agent=ctx.get("ua"),
            request_id=ctx.get("request_id"),
            commit=False,
            strict=True,
        )

        db.commit()
        db.refresh(row)

        # File audit — independent path.
        write_audit_log(
            AUDIT_KIND_PRICING_UPDATED,
            actor["user_id"],
            {
                "plan_id": plan_id,
                "plan_name": row.name,
                "before": before,
                "after": after,
                "ip": ctx.get("ip"),
                "actor_username": caller_username,
            },
        )

        return _serialise(db, row)
    finally:
        db.close()


__all__ = ["router"]
