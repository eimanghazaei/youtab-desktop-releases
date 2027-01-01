"""Usage read routes — the authenticated account-usage endpoint.

``GET /v1/usage/me`` returns the caller's own usage (monthly %, token totals,
per-model daily limits) computed server-side from the authenticated org id.
The org id is never read from a request, so a caller cannot query another
account's usage (OWASP A01).
"""

from __future__ import annotations

import asyncio

from app.auth.dependencies import get_current_user, require_active_account_session
from app.auth.register_service import personal_tenant_id
from app.commerce.admin_service import PRODUCT_ID
from app.commerce.catalogue import CommerceRefused, retail_for_entitlement
from app.commerce.contracts import SUPPORTED_CURRENCIES
from app.commerce.tax_policy import SIMORGH_API_TAX_PRODUCT_ID, TaxPolicyError, tax_minor_units
from app.commerce.tax_policy import active_policy as active_tax_policy
from app.db.database import SessionLocal
from app.db.usage_ledger_models import (
    SimorghApiPurchase,
    UsageCreditFunding,
    UsageLedgerEvent,
    UsageReservation,
)
from app.db.user_models import ROLE_TENANT_ADMIN
from app.usage.binding import AuthorityRefused, resolve_authority
from app.usage.read import account_usage_summary
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select, text

router = APIRouter(prefix="/v1/usage", tags=["usage"])


class SimorghQuoteRequest(BaseModel):
    amount_minor: int = Field(gt=0, le=9_000_000_000_000, strict=True)


def _compute(tenant_id: str) -> dict:
    """Open a session, read the summary, close. Synchronous (runs off-loop)."""
    db = SessionLocal()
    try:
        now = db.execute(text("SELECT now()")).scalar_one()
        return account_usage_summary(db, tenant_id=tenant_id, now=now)
    finally:
        db.close()


@router.get("/me")
async def my_usage(user: dict = Depends(get_current_user)) -> dict:
    """The authenticated account's usage summary."""
    return await asyncio.to_thread(_compute, user["tenant_id"])


def _retail_statement(user: dict) -> dict:
    db = SessionLocal()
    try:
        # Funding, holds and earned events must come from one committed snapshot.
        db.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
        account_id = _retail_account(db, user)
        if db.scalar(select(SimorghApiPurchase.id).where(
            SimorghApiPurchase.billing_account_id == account_id,
            SimorghApiPurchase.state == "refunded",
        ).limit(1)):
            raise HTTPException(status_code=503, detail="retail_statement_unavailable")
        now = db.execute(text("SELECT now()")).scalar_one()
        try:
            authority = resolve_authority(db, billing_account_id=account_id, product_id=PRODUCT_ID, now=now)
            offering = retail_for_entitlement(
                db, product_id=PRODUCT_ID, entitlement_version_id=authority.entitlement_version_id,
            )
            tariff = offering.document.simorgh_usage_tariff
            if tariff is None:
                raise CommerceRefused("retail_tariff_missing", "published retail tariff is unavailable")
        except (AuthorityRefused, CommerceRefused) as error:
            raise HTTPException(status_code=503, detail="retail_statement_unavailable") from error

        account = (UsageReservation.billing_account_id == account_id,
                   UsageReservation.product_id == PRODUCT_ID)
        units = (UsageReservation.retail_currency == tariff.currency,
                 UsageReservation.retail_units_per_major == tariff.units_per_major)
        incompatible_hold = db.scalar(select(UsageReservation.id).where(
            *account, UsageReservation.state == "reserved",
            UsageReservation.retail_commercial_version_id.is_not(None),
            ~((UsageReservation.retail_currency == tariff.currency) &
              (UsageReservation.retail_units_per_major == tariff.units_per_major)),
        ).limit(1))
        incompatible_funding = db.scalar(select(UsageCreditFunding.id).where(
            UsageCreditFunding.billing_account_id == account_id,
            UsageCreditFunding.product_id == PRODUCT_ID,
            ~((UsageCreditFunding.currency == tariff.currency) &
              (UsageCreditFunding.units_per_major == tariff.units_per_major)),
        ).limit(1))
        if incompatible_hold or incompatible_funding:
            raise HTTPException(status_code=503, detail="retail_statement_unavailable")

        funded = db.scalar(select(func.coalesce(func.sum(UsageCreditFunding.amount_units), 0)).where(
            UsageCreditFunding.billing_account_id == account_id,
            UsageCreditFunding.product_id == PRODUCT_ID,
            UsageCreditFunding.currency == tariff.currency,
            UsageCreditFunding.units_per_major == tariff.units_per_major,
        ))
        held = db.scalar(select(func.coalesce(func.sum(UsageReservation.retail_reserved_units), 0)).where(
            *account, *units, UsageReservation.state == "reserved",
        ))
        settled = (UsageLedgerEvent.event_type.in_(("settled", "settled_late")),
                   UsageLedgerEvent.retail_delta_units > 0)
        earned = db.scalar(select(func.coalesce(func.sum(UsageLedgerEvent.retail_delta_units), 0))
            .join(UsageReservation, UsageReservation.id == UsageLedgerEvent.reservation_id)
            .where(*account, *units, *settled))
        unknown = db.scalar(select(UsageLedgerEvent.id)
            .join(UsageReservation, UsageReservation.id == UsageLedgerEvent.reservation_id)
            .where(*account, *units, *settled,
                   or_(
                       ~UsageLedgerEvent.reason_code.in_((
                           "verified_code_task", "verified_model_calculation",
                           "retail_model_turn",
                       )),
                       UsageLedgerEvent.reason_code.is_(None),
                       (UsageLedgerEvent.reason_code == "verified_model_calculation") &
                       (UsageLedgerEvent.usage_source != "provider_reported"),
                       (UsageLedgerEvent.reason_code == "retail_model_turn") &
                       (UsageLedgerEvent.usage_source != "provider_reported"),
                   )).limit(1))
        adjustment = db.scalar(select(UsageLedgerEvent.id)
            .join(UsageReservation, UsageReservation.id == UsageLedgerEvent.reservation_id)
            .where(*account, *units, UsageLedgerEvent.event_type == "adjusted",
                   UsageLedgerEvent.retail_delta_units != 0).limit(1))
        if unknown or adjustment or funded < held + earned:
            raise HTTPException(status_code=503, detail="retail_statement_unavailable")
        settlement_count = db.scalar(select(func.count(UsageLedgerEvent.id))
            .join(UsageReservation, UsageReservation.id == UsageLedgerEvent.reservation_id)
            .where(*account, *units, *settled))
        day = func.date(func.timezone("UTC", UsageLedgerEvent.occurred_at))
        since = db.execute(text("SELECT now() - interval '30 days'")).scalar_one()
        daily = db.execute(select(day, func.sum(UsageLedgerEvent.retail_delta_units),
                                  func.count(UsageLedgerEvent.id))
            .join(UsageReservation, UsageReservation.id == UsageLedgerEvent.reservation_id)
            .where(*account, *units, *settled, UsageLedgerEvent.occurred_at >= since)
            .group_by(day).order_by(day)).all()
        rows = db.execute(select(UsageLedgerEvent, UsageReservation)
            .join(UsageReservation, UsageReservation.id == UsageLedgerEvent.reservation_id)
            .where(*account, *units, *settled)
            .order_by(UsageLedgerEvent.occurred_at.desc(), UsageLedgerEvent.id.desc())
            .limit(101)).all()
        return {
            "scope": "personal" if account_id == personal_tenant_id(user["user_id"]) else "organization",
            "currency": tariff.currency, "units_per_major": str(tariff.units_per_major),
            "minor_units_per_major": str(10 ** SUPPORTED_CURRENCIES[tariff.currency]),
            "price_version_id": offering.version_id,
            "rates": {
                "verified_code_task_units": str(tariff.verified_code_task_units),
                "input_per_million_units": str(tariff.input_per_million_units),
                "output_per_million_units": str(tariff.output_per_million_units),
            },
            "credit": {"funded_units": str(funded), "held_units": str(held),
                       "settled_units": str(earned), "available_units": str(funded - held - earned)},
            "verified_task_count": str(settlement_count),
            "daily": [{"date": str(date), "charge_units": str(charge),
                       "verified_tasks": str(count)} for date, charge, count in daily],
            "settlements": [{"receipt_id": event.id, "occurred_at": event.occurred_at.isoformat(),
                             "charge_units": str(event.retail_delta_units),
                             "price_version_id": reservation.retail_commercial_version_id,
                             "kind": event.reason_code,
                             "input_tokens": str(event.cached_input_tokens + event.uncached_input_tokens),
                             "output_tokens": str(event.output_tokens + event.reasoning_tokens),
                             "cached_input_tokens": str(event.cached_input_tokens),
                             "reasoning_tokens": str(event.reasoning_tokens)}
                            for event, reservation in rows[:100]],
            "settlements_limited": len(rows) > 100,
        }
    finally:
        db.close()


@router.get("/simorgh/me")
async def my_simorgh_statement(user: dict = Depends(get_current_user)) -> dict:
    """Only the authenticated account's independently earned retail ledger."""
    return await asyncio.to_thread(_retail_statement, user)


def _retail_account(db, user: dict) -> str:
    require_active_account_session(db, user=user)
    account_id = user["tenant_id"]
    if account_id != personal_tenant_id(user["user_id"]) and user["role"] != ROLE_TENANT_ADMIN:
        raise HTTPException(status_code=403, detail="retail_statement_denied")
    return account_id


def _simorgh_quote(user: dict, amount_minor: int) -> dict:
    from app.usage.payment_routes import checkout_available

    db = SessionLocal()
    try:
        db.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
        account_id = _retail_account(db, user)
        now = db.execute(text("SELECT now()")).scalar_one()
        try:
            authority = resolve_authority(db, billing_account_id=account_id, product_id=PRODUCT_ID, now=now)
            offering = retail_for_entitlement(
                db, product_id=PRODUCT_ID, entitlement_version_id=authority.entitlement_version_id,
            )
            tax = active_tax_policy(db, product_id=SIMORGH_API_TAX_PRODUCT_ID, now=now)
            if offering.document.simorgh_usage_tariff is None:
                raise CommerceRefused("retail_tariff_missing", "published retail tariff is unavailable")
        except (AuthorityRefused, CommerceRefused, TaxPolicyError) as error:
            raise HTTPException(status_code=503, detail="simorgh_purchase_policy_unavailable") from error
        tariff = offering.document.simorgh_usage_tariff
        minor_scale = 10 ** SUPPORTED_CURRENCIES[tariff.currency]
        if amount_minor * tariff.units_per_major % minor_scale:
            raise HTTPException(status_code=503, detail="simorgh_purchase_precision_unavailable")
        vat = tax_minor_units(amount_minor, tax.vat_basis_points)
        gross = amount_minor + vat
        credit = amount_minor * tariff.units_per_major // minor_scale
        if gross > 9_223_372_036_854_775_807 or credit > 9_223_372_036_854_775_807:
            raise HTTPException(status_code=422, detail="simorgh_purchase_amount_too_large")
        return {
            "currency": tariff.currency, "minor_units_per_major": str(minor_scale),
            "net_minor": str(amount_minor),
            "vat_minor": str(vat), "gross_minor": str(gross),
            "vat_basis_points": tax.vat_basis_points,
            "credit_units": str(credit), "credit_units_per_major": str(tariff.units_per_major),
            "price_version_id": offering.version_id, "tax_policy_version_id": tax.id,
            "checkout_available": checkout_available(),
        }
    finally:
        db.close()


@router.post("/simorgh/quote")
async def my_simorgh_quote(body: SimorghQuoteRequest, user: dict = Depends(get_current_user)) -> dict:
    """Quote only; a later verified payment must bind these immutable versions."""
    return await asyncio.to_thread(_simorgh_quote, user, body.amount_minor)


__all__ = ["router"]
