"""DEPRECATED (2026-08): the request-count quota below is superseded.

The daily request limit now comes from the versioned entitlement's Compute Unit
allowance, enforced by the governance reserve/settle seam
(``app.inference.usage_gate`` / ``app.youtab_chat.usage_gate``). This module
and its ``enforce_request_quota`` are no longer called from any route; they are
kept only so existing imports and the legacy ``usage_records`` rows remain
readable. Do not add new callers.
"""

from datetime import UTC, datetime
from uuid import uuid4

from app.db.database import SessionLocal
from app.db.plan_models import Plan
from app.db.subscription_models import Subscription
from app.db.usage_models import UsageRecord
from fastapi import HTTPException
from sqlalchemy.orm import Session


def get_active_plan(db: Session, org_id: str, product_id: str):
    subscription = (
        db.query(Subscription)
        .filter(
            Subscription.org_id == org_id,
            Subscription.product_id == product_id,
            Subscription.active,
            Subscription.status == "active",
        )
        .first()
    )

    if not subscription:
        raise HTTPException(status_code=403, detail="no_active_subscription")

    plan = db.query(Plan).filter(Plan.id == subscription.plan_id, Plan.active).first()

    if not plan:
        raise HTTPException(status_code=403, detail="invalid_plan")

    return plan


def get_usage(db: Session, org_id: str, product_id: str, metric: str):
    today = datetime.now(UTC).date()

    record = (
        db.query(UsageRecord)
        .filter(
            UsageRecord.org_id == org_id,
            UsageRecord.product_id == product_id,
            UsageRecord.metric == metric,
            UsageRecord.usage_date == today,
        )
        .first()
    )

    if not record:
        record = UsageRecord(
            id=str(uuid4()),
            org_id=org_id,
            product_id=product_id,
            metric=metric,
            usage_date=today,
            count=0,
        )
        db.add(record)
        db.commit()
        db.refresh(record)

    return record


def enforce_request_quota(org_id: str, product_id: str):
    db = SessionLocal()

    try:
        plan = get_active_plan(db, org_id, product_id)

        # Ensure the row exists (creates + commits on first use of the day).
        get_usage(db, org_id, product_id, "requests")

        # Re-read the row under a row lock so the check-and-increment is
        # atomic. Without this, N concurrent requests all read the same
        # count, all pass the check, then all increment — letting a caller
        # exceed max_requests_per_day by racing (OWASP A01 / TOCTOU). On
        # SQLite (tests) with_for_update is a harmless no-op; on Postgres it
        # serialises concurrent callers on this row.
        today = datetime.now(UTC).date()
        usage = (
            db.query(UsageRecord)
            .filter(
                UsageRecord.org_id == org_id,
                UsageRecord.product_id == product_id,
                UsageRecord.metric == "requests",
                UsageRecord.usage_date == today,
            )
            .with_for_update()
            .first()
        )

        if usage.count >= plan.max_requests_per_day:
            raise HTTPException(status_code=429, detail="daily_quota_exceeded")

        usage.count += 1
        db.commit()

        return {
            "allowed": True,
            "used": usage.count,
            "limit": plan.max_requests_per_day,
            "plan": plan.name,
        }
    finally:
        db.close()
