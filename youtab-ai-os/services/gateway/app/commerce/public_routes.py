"""Public storefront routes — the pricing a buyer sees, with no auth.

These are the read-only surface that the website pricing page and the app
subscription screen both read from. They expose only what the Superadmin has
PUBLISHED: a package with no published version is simply absent, and a
checkout quote is derived server-side from the published version, never
accepted from the client.

OWASP mapping
-------------
* A01 Broken Access Control — public by design; read-only; nothing here can
  change a price or grant anything.
* A05 Security Misconfiguration — a package with no published price is omitted,
  and a quote for an unavailable package is a 404, never a fabricated price.
"""

from __future__ import annotations

from app.commerce.contracts import BillingInterval, Channel
from app.db.database import SessionLocal
from fastapi import APIRouter, HTTPException
from sqlalchemy.orm import Session

from . import admin_service, catalogue
from .public_schemas import QuoteOut, StorefrontPackageOut, StorefrontQuoteOut

router = APIRouter(prefix="/v1/storefront", tags=["storefront"])


def _serialize_offering(offering: catalogue.StorefrontOffering) -> StorefrontPackageOut:
    return StorefrontPackageOut(
        package_key=offering.package_key,
        display_name=offering.display_name,
        description=offering.description,
        features=list(offering.features),
        storefront_order=offering.storefront_order,
        purchasable=offering.purchasable,
        seat_based=offering.seat_based,
        tax_treatment=offering.tax_treatment.value,
        tax_notice=offering.tax_notice,
        quote_on_request=offering.quote_on_request,
        quotes=[
            StorefrontQuoteOut(
                billing_interval=q.billing_interval.value,
                currency=q.currency,
                original_price_minor=q.original_price_minor,
                final_price_minor=q.final_price_minor,
                discount_amount_minor=q.discount_amount_minor,
                discount_active=q.discount_active,
                discount_kind=(q.discount_kind.value if q.discount_kind else None),
                discount_value=q.discount_value,
                tax_treatment=q.tax_treatment.value,
            )
            for q in offering.quotes
        ],
    )


@router.get("/", response_model=list[StorefrontPackageOut])
async def list_storefront(
    channel: Channel | None = None,
    currency: str | None = None,
    locale: str | None = None,
) -> list[StorefrontPackageOut]:
    """Every publicly listed package with a published version, priced now."""
    db: Session = SessionLocal()
    try:
        offerings = catalogue.storefront(
            db,
            product_id=admin_service.PRODUCT_ID,
            channel=channel,
            currency=currency,
            locale=locale,
        )
        return [_serialize_offering(o) for o in offerings]
    finally:
        db.close()


@router.get("/{package_key}/quote", response_model=QuoteOut)
async def quote_purchase(
    package_key: str,
    billing_interval: BillingInterval = BillingInterval.MONTHLY,
    currency: str = "EUR",
    channel: Channel = Channel.WEB,
) -> QuoteOut:
    """The amount a checkout may charge for this package, bound to a digest."""
    db: Session = SessionLocal()
    try:
        try:
            q = catalogue.quote_purchase(
                db,
                product_id=admin_service.PRODUCT_ID,
                package_key=package_key,
                billing_interval=billing_interval,
                currency=currency,
                channel=channel,
            )
        except catalogue.CommerceRefused as error:
            raise HTTPException(
                status_code=404,
                detail={"code": error.code, "message": error.detail},
            ) from error
        return QuoteOut(
            package_key=q.package_key,
            billing_interval=q.billing_interval.value,
            currency=q.currency,
            channel=q.channel.value,
            original_price_minor=q.original_price_minor,
            final_price_minor=q.final_price_minor,
            discount_amount_minor=q.discount_amount_minor,
            discount_active=q.discount_active,
            tax_treatment=q.tax_treatment.value,
            quote_digest=q.quote_digest,
        )
    finally:
        db.close()


__all__ = ["router"]
