"""Owner-only read and immutable publish API for engine usage pricing."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from app.auth import audit
from app.auth.dependencies import require_super_admin
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_CREDIT_GRANT, SCOPE_PRICING
from app.commerce.admin_service import PRODUCT_ID
from app.core.settings import get_settings
from app.db.agent_call_wallet_models import (
    KIND_TOPUP,
    STATUS_PAID,
    AgentCallWalletTransaction,
)
from app.db.database import CommerceAdminSessionLocal, SessionLocal
from app.db.usage_ledger_models import PricingPolicyVersion, UsageReservation
from app.db.user_models import PLATFORM_TENANT_ID
from app.usage.admin_pricing import PricingPublishError, publish_policy
from app.usage.credit_grants import CreditGrantRefused, post_owner_grant
from app.usage.pricing import PricingPolicyDocument
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import distinct, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/superadmin/usage-pricing", tags=["superadmin"])


class PublishUsagePricingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document: PricingPolicyDocument
    reason: str = Field(min_length=3, max_length=255)


class OwnerCreditGrantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    billing_account_id: str = Field(min_length=1, max_length=64)
    amount_major: Decimal = Field(gt=0, max_digits=18, decimal_places=9)
    grant_ref: str = Field(min_length=1, max_length=100)
    reason: str = Field(min_length=3, max_length=255)


def _require_pricing_writer_configured() -> None:
    """Fail closed when production lacks the declared least-privilege writer."""
    settings = get_settings()
    if not settings.is_production:
        return
    if not settings.commerce_admin_database_url or not settings.db_commerce_admin_role:
        raise HTTPException(status_code=503, detail="pricing publication is not configured")
    if make_url(settings.commerce_admin_database_url).username != settings.db_commerce_admin_role:
        raise HTTPException(status_code=503, detail="pricing writer identity is misconfigured")


def _out(row: PricingPolicyVersion) -> dict[str, Any]:
    return {
        "id": row.id,
        "policy_version": row.policy_version,
        "status": row.status,
        "effective_from": row.effective_from,
        "effective_until": row.effective_until,
        "config_digest": row.config_digest,
        "provenance_ref": row.provenance_ref,
        "document": row.config,
    }


@router.get("")
async def list_usage_pricing(_actor=Depends(require_super_admin())) -> list[dict[str, Any]]:
    db: Session = SessionLocal()
    try:
        rows = db.execute(
            select(PricingPolicyVersion)
            .where(PricingPolicyVersion.product_id == PRODUCT_ID)
            .order_by(PricingPolicyVersion.effective_from.desc())
        ).scalars()
        return [_out(row) for row in rows]
    finally:
        db.close()


@router.get("/monitoring")
async def usage_cost_monitoring(_actor=Depends(require_super_admin())) -> dict[str, Any]:
    """Real settled-cost aggregates for the Owner panel; no provider secrets."""
    db: Session = SessionLocal()
    try:
        now = datetime.now(UTC)
        month_start = now - timedelta(days=30)
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

        def totals(since: datetime):
            return db.execute(
                select(
                    func.coalesce(func.sum(UsageReservation.settled_micro_usd), 0),
                    func.count(),
                    func.count(distinct(UsageReservation.billing_account_id)),
                    func.coalesce(func.sum(UsageReservation.overage_micro_usd), 0),
                ).where(
                    UsageReservation.resolved_at >= since,
                    UsageReservation.state.in_(("settled", "expired_settled")),
                )
            ).one()

        today = totals(day_start)
        month = totals(month_start)
        engines = db.execute(
            select(
                UsageReservation.engine_id,
                func.coalesce(func.sum(UsageReservation.settled_micro_usd), 0),
                func.count(),
            )
            .where(
                UsageReservation.resolved_at >= month_start,
                UsageReservation.state.in_(("settled", "expired_settled")),
            )
            .group_by(UsageReservation.engine_id)
            .order_by(func.sum(UsageReservation.settled_micro_usd).desc())
        ).all()
        series_start = (now - timedelta(days=89)).replace(hour=0, minute=0, second=0, microsecond=0)
        cost_rows = db.execute(
            select(
                func.date(UsageReservation.resolved_at),
                func.coalesce(func.sum(UsageReservation.settled_micro_usd), 0),
            )
            .where(
                UsageReservation.resolved_at >= series_start,
                UsageReservation.state.in_(("settled", "expired_settled")),
            )
            .group_by(func.date(UsageReservation.resolved_at))
        ).all()
        revenue_rows = db.execute(
            select(
                func.date(AgentCallWalletTransaction.created_at),
                func.coalesce(func.sum(AgentCallWalletTransaction.commission_cents), 0),
            )
            .where(
                AgentCallWalletTransaction.created_at >= series_start,
                AgentCallWalletTransaction.kind == KIND_TOPUP,
                AgentCallWalletTransaction.status == STATUS_PAID,
            )
            .group_by(func.date(AgentCallWalletTransaction.created_at))
        ).all()
        costs = {str(day): int(value) for day, value in cost_rows}
        # One euro cent is 10,000 micro-euro. Commission is the platform's
        # recognised wallet revenue; gross top-up includes customer credit and
        # VAT and must not be presented as revenue.
        revenue = {str(day): int(value) * 10_000 for day, value in revenue_rows}
        telemetry_series = []
        for offset in range(90):
            day = (series_start + timedelta(days=offset)).date().isoformat()
            telemetry_series.append(
                {
                    "date": day,
                    "revenue_micro_eur": revenue.get(day, 0),
                    "cost_micro_eur": costs.get(day, 0),
                }
            )
        return {
            "generated_at": now,
            "currency": "EUR",
            "today": {
                "settled_micro_eur": int(today[0]),
                "operations": int(today[1]),
                "accounts": int(today[2]),
                "overage_micro_eur": int(today[3]),
            },
            "rolling_30d": {
                "settled_micro_eur": int(month[0]),
                "operations": int(month[1]),
                "accounts": int(month[2]),
                "overage_micro_eur": int(month[3]),
            },
            "by_engine_30d": [
                {"engine_id": engine, "settled_micro_eur": int(cost), "operations": int(count)}
                for engine, cost, count in engines
            ],
            "telemetry_series": telemetry_series,
            "telemetry_scope": {
                "days": 90,
                "revenue_source": "paid wallet top-up commission ledger",
                "cost_source": "settled usage reservation ledger",
            },
        }
    finally:
        db.close()


@router.post("/publish", dependencies=[Depends(require_step_up(SCOPE_PRICING))])
async def publish_usage_pricing(
    body: PublishUsagePricingRequest,
    request: Request,
    actor=Depends(require_super_admin()),
) -> dict[str, Any]:
    _require_pricing_writer_configured()
    db: Session = CommerceAdminSessionLocal()
    try:
        try:
            row = publish_policy(
                db,
                document=body.document,
                product_id=PRODUCT_ID,
                actor_user_id=actor["user_id"],
                reason=body.reason,
            )
            audit.record(
                db,
                kind="usage_pricing_published",
                org_id=actor.get("tenant_id") or PLATFORM_TENANT_ID,
                user_id=actor["user_id"],
                actor_user_id=actor["user_id"],
                payload={
                    "policy_version": row.policy_version,
                    "config_digest": row.config_digest,
                    "reason": body.reason,
                },
                ip_address=request.client.host if request.client else None,
                user_agent=request.headers.get("user-agent"),
                request_id=request.headers.get("x-request-id"),
                commit=False,
                strict=True,
            )
            db.commit()
            db.refresh(row)
            return _out(row)
        except PricingPublishError as error:
            db.rollback()
            raise HTTPException(status_code=422, detail=str(error)) from error
        except Exception:
            db.rollback()
            raise
    finally:
        db.close()


@router.post("/credit-grants", dependencies=[Depends(require_step_up(SCOPE_CREDIT_GRANT))])
async def post_customer_credit_grant(
    body: OwnerCreditGrantRequest,
    request: Request,
    actor=Depends(require_super_admin()),
) -> dict[str, Any]:
    _require_pricing_writer_configured()
    db: Session = CommerceAdminSessionLocal()
    try:
        receipt, replayed = post_owner_grant(
            db, billing_account_id=body.billing_account_id,
            amount_major=body.amount_major, grant_ref=body.grant_ref,
            actor_user_id=actor["user_id"],
        )
        if not replayed:
            audit.record(
                db, kind="simorgh_credit_owner_granted",
                org_id=actor.get("tenant_id") or PLATFORM_TENANT_ID,
                user_id=actor["user_id"], actor_user_id=actor["user_id"],
                payload={"receipt_id": receipt.id, "billing_account_id": receipt.billing_account_id,
                         "amount_units": receipt.amount_units, "currency": receipt.currency,
                         "units_per_major": receipt.units_per_major, "reason": body.reason},
                ip_address=request.client.host if request.client else None,
                user_agent=request.headers.get("user-agent"),
                request_id=request.headers.get("x-request-id"),
                commit=False, strict=True,
            )
        db.commit()
        return {
            "receipt_id": receipt.id, "billing_account_id": receipt.billing_account_id,
            "amount_units": receipt.amount_units, "currency": receipt.currency,
            "units_per_major": receipt.units_per_major, "replayed": replayed,
        }
    except CreditGrantRefused as error:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


__all__ = ["router"]
