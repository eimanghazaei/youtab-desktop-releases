"""Public read-only endpoint for the marketing /price page.

``GET /v1/plans/public``
    Returns every ACTIVE plan with only the display fields (no
    subscription counts, no audit trail, no capacity levers).
    No auth required — this is the endpoint that the marketing
    tier cards on ``youtab.io/pc/price.html`` and
    ``youtab.io/mobile/price.html`` fetch on page load.

Ordering follows ``display_order`` ascending (nulls last), then
``name`` for tie-breaking.

Security notes:

* No auth — the surface is meant to be crawlable. The response
  contains only marketing-safe fields (see ``PublicPlanOut``).
* Only rows where ``active = true`` are returned. Suspended tiers
  never appear on the public catalog.
* No `active_subscriptions` counter here — leaking that number
  would tell a competitor how many customers each tier has.
"""

from __future__ import annotations

from app.db.database import SessionLocal
from app.db.plan_models import Plan
from app.superadmin.pricing_schemas import PublicPlanOut
from fastapi import APIRouter
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/plans", tags=["plans-public"])


def _serialise(row: Plan) -> PublicPlanOut:
    return PublicPlanOut(
        id=row.id,
        name=row.name,
        display_name=row.display_name,
        price_monthly=row.price_monthly,
        price_annual=row.price_annual,
        original_price_monthly=row.original_price_monthly,
        original_price_annual=row.original_price_annual,
        period_label=row.period_label,
        features=(list(row.features) if row.features else None),
        cta_label=row.cta_label,
        cta_link=row.cta_link,
        display_order=(int(row.display_order) if row.display_order is not None else None),
        highlighted=bool(row.highlighted),
    )


@router.get("/public", response_model=list[PublicPlanOut])
async def list_public_plans() -> list[PublicPlanOut]:
    """List every active plan for the marketing /price page. No auth."""
    db: Session = SessionLocal()
    try:
        rows = (
            db.query(Plan)
            .filter(Plan.active.is_(True))
            # NULLs LAST for display_order so unset rows fall to the
            # end. Portable across postgres/sqlite via COALESCE.
            .order_by(
                Plan.display_order.is_(None),
                Plan.display_order.asc(),
                Plan.name.asc(),
            )
            .all()
        )
        return [_serialise(r) for r in rows]
    finally:
        db.close()


__all__ = ["router"]
