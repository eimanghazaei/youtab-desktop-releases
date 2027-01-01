"""Customer Simorgh checkout and server-verified Mollie notification."""

from __future__ import annotations

import os
import re
from html import escape
from urllib.parse import urlsplit

from app.agent_call_wallet import mollie_client
from app.agent_call_wallet.routes import unreachable_webhook_reason, validated_redirect_url
from app.auth.dependencies import get_current_user
from app.commerce.admin_service import PRODUCT_ID
from app.core.settings import get_settings
from app.db.database import CommerceAdminSessionLocal, SessionLocal
from app.db.usage_ledger_models import SimorghApiInvoice, SimorghApiPurchase, UsageCreditFunding
from app.security.effect_kill_switch import EffectKillSwitchRefused
from app.security.payment_effect_gate import payment_effect_permit
from app.usage.purchases import (
    BillingIdentity,
    PurchaseRefused,
    apply_verified_payment,
    require_purchase_account_open,
    stage_purchase,
)
from app.usage.routes import _retail_account
from app.voice.service import _public_base_url
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError, SQLAlchemyError

router = APIRouter(prefix="/v1/usage/simorgh", tags=["usage"])
invoice_read_router = APIRouter(prefix="/v1/usage/simorgh", tags=["usage"])
_RETURN_URL = validated_redirect_url("https://youtab.io/Api_Simorgh/")


def _require_matching_payment(payment, purchase) -> None:
    if (
        not re.fullmatch(r"tr_[A-Za-z0-9]{1,64}", payment.payment_id)
        or purchase.provider_payment_id not in (None, payment.payment_id)
        or payment.amount_cents != purchase.gross_minor
        or payment.currency != purchase.currency
        or not isinstance(payment.metadata, dict)
        or payment.metadata.get("simorgh_purchase_id") != purchase.id
        or payment.metadata.get("billing_account_id") != purchase.billing_account_id
    ):
        raise mollie_client.MollieError("payment checkout evidence is inconsistent")


def _verified_checkout_url(payment, purchase) -> str:
    _require_matching_payment(payment, purchase)
    if not isinstance(payment.checkout_url, str):
        raise mollie_client.MollieError("payment checkout evidence is inconsistent")
    checkout_url = urlsplit(payment.checkout_url)
    if (checkout_url.scheme != "https"
            or not (checkout_url.hostname == "mollie.com"
                    or (checkout_url.hostname or "").endswith(".mollie.com"))
            or checkout_url.username or checkout_url.password):
        raise mollie_client.MollieError("payment checkout evidence is inconsistent")
    return payment.checkout_url


def _payment_writer_ready() -> bool:
    settings = get_settings()
    if not settings.is_production:
        return True
    try:
        writer = make_url(settings.commerce_admin_database_url).username
    except ArgumentError:
        return False
    return bool(writer and writer == settings.db_commerce_admin_role)


def checkout_available() -> bool:
    """Advertise checkout only when its existing external-effect prerequisites exist."""
    try:
        if not mollie_client.is_configured() or not _payment_writer_ready():
            return False
        _seller_billing_identity()
        return not unreachable_webhook_reason(
            f"{_public_base_url()}/v1/usage/simorgh/webhook/mollie"
        )
    except (HTTPException, ValueError):
        return False


class CheckoutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    amount_minor: int = Field(gt=0, le=9_000_000_000_000, strict=True)
    idempotency_key: str = Field(pattern=r"^[A-Za-z0-9._:-]{8,128}$", strict=True)
    price_version_id: str = Field(min_length=1, max_length=64, strict=True)
    tax_policy_version_id: str = Field(min_length=1, max_length=64, strict=True)
    gross_minor: int = Field(gt=0, strict=True)
    billing_identity: BillingIdentity


def _seller_billing_identity() -> BillingIdentity:
    try:
        seller = BillingIdentity.model_validate({
            "name": os.getenv("YOUTAB_LEGAL_NAME"),
            "address_line1": os.getenv("YOUTAB_LEGAL_ADDRESS_LINE1"),
            "postal_code": os.getenv("YOUTAB_LEGAL_POSTAL_CODE"),
            "city": os.getenv("YOUTAB_LEGAL_CITY"),
            "country_code": os.getenv("YOUTAB_LEGAL_COUNTRY_CODE"),
            "email": os.getenv("YOUTAB_SUPPORT_EMAIL"),
            "vat_id": os.getenv("YOUTAB_VAT_ID"),
            "registration_id": os.getenv("YOUTAB_KVK"),
        })
    except ValidationError as error:
        raise HTTPException(status_code=503, detail="simorgh_seller_identity_unavailable") from error
    if not seller.vat_id or not seller.registration_id:
        raise HTTPException(status_code=503, detail="simorgh_seller_identity_unavailable")
    return seller


def _invoice_html(invoice: SimorghApiInvoice, *, payment_reversed: bool = False) -> str:
    snapshot = invoice.snapshot
    if not isinstance(snapshot, dict):
        raise PurchaseRefused("invoice snapshot is invalid")
    try:
        buyer = BillingIdentity.model_validate(snapshot["buyer"])
        seller = BillingIdentity.model_validate(snapshot["seller"])
        net, vat, gross = (snapshot[key] for key in ("net_minor", "vat_minor", "gross_minor"))
        issued, service = snapshot["issued_at"], snapshot["service"]
        rate = snapshot["vat_basis_points"]
        if (snapshot["number"] != f"SIM-{invoice.number:07d}"
                or snapshot["currency"] != "EUR" or snapshot["minor_units_per_major"] != 100
                or any(type(value) is not int or value < 0 for value in (net, vat, gross))
                or type(rate) is not int or not 0 <= rate <= 10_000
                or net + vat != gross or not seller.vat_id or not seller.registration_id
                or not isinstance(issued, str) or not isinstance(service, str)):
            raise ValueError("invoice totals or identity disagree")
    except (KeyError, ValueError, ValidationError) as error:
        raise PurchaseRefused("invoice snapshot is invalid") from error

    def address(identity: BillingIdentity) -> str:
        return "<br>".join(escape(value) for value in (
            identity.name, identity.address_line1,
            f"{identity.postal_code} {identity.city}", identity.country_code,
        ))

    def money(minor: int) -> str:
        return f"EUR {minor // 100}.{minor % 100:02d}"

    reversal_note = ("<p>Payment reversal recorded. This original invoice is retained; "
                     "a credit note and balance reconciliation are pending.</p>"
                     if payment_reversed else "")
    total_label = "Original invoiced total" if payment_reversed else "Total paid"
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<title>Youtab Simorgh invoice</title></head><body>"
            f"<h1>Youtab Simorgh · {escape(snapshot['number'])}</h1>"
            f"<p>Issued: {escape(issued)}</p>"
            f"<h2>Seller</h2><p>{address(seller)}<br>VAT {escape(seller.vat_id)}"
            f"<br>Registration {escape(seller.registration_id)}</p>"
            f"<h2>Bill to</h2><p>{address(buyer)}<br>{escape(buyer.email)}"
            f"{'<br>VAT ' + escape(buyer.vat_id) if buyer.vat_id else ''}</p>"
            f"<p>Service: {escape(service)}</p>"
            f"<p>Net: {money(net)}<br>VAT {rate // 100}.{rate % 100:02d}%: {money(vat)}"
            f"<br>{total_label}: {money(gross)}</p>{reversal_note}</body></html>")


def _verified_invoice_documents(db, rows: list[SimorghApiInvoice]) -> dict[str, str]:
    if not rows:
        return {}
    purchases = {row.id: row for row in db.scalars(select(SimorghApiPurchase).where(
        SimorghApiPurchase.id.in_([invoice.purchase_id for invoice in rows]),
    ))}
    refs = [f"mollie:{purchase.provider_payment_id}" for purchase in purchases.values()
            if purchase.provider_payment_id]
    receipts = {row.source_ref: row for row in db.scalars(select(UsageCreditFunding).where(
        UsageCreditFunding.source_ref.in_(refs),
    ))}
    states = {}
    for invoice in rows:
        purchase = purchases.get(invoice.purchase_id)
        receipt = receipts.get(f"mollie:{purchase.provider_payment_id}") if purchase else None
        snapshot = invoice.snapshot
        if (purchase is None or purchase.state not in ("paid", "refunded")
                or not isinstance(snapshot, dict)
                or invoice.billing_account_id != purchase.billing_account_id
                or receipt is None or receipt.billing_account_id != purchase.billing_account_id
                or receipt.product_id != PRODUCT_ID or receipt.currency != purchase.currency
                or receipt.units_per_major != purchase.credit_units_per_major
                or receipt.amount_units != purchase.credit_units
                or receipt.source_kind != "verified_payment"
                or snapshot.get("payment_id") != purchase.provider_payment_id
                or snapshot.get("buyer") != purchase.buyer_billing_identity
                or snapshot.get("seller") != purchase.seller_billing_identity
                or snapshot.get("net_minor") != purchase.net_minor
                or snapshot.get("vat_minor") != purchase.vat_minor
                or snapshot.get("gross_minor") != purchase.gross_minor
                or snapshot.get("vat_basis_points") != purchase.vat_basis_points
                or snapshot.get("commercial_version_id") != purchase.commercial_version_id
                or snapshot.get("commercial_digest") != purchase.commercial_digest
                or snapshot.get("tax_policy_version_id") != purchase.tax_policy_version_id):
            raise PurchaseRefused("invoice has no matching verified funding")
        _invoice_html(invoice, payment_reversed=purchase.state == "refunded")
        states[invoice.id] = purchase.state
    return states


@router.get("/invoices")
@invoice_read_router.get("/invoices")
async def invoices(user: dict = Depends(get_current_user)) -> dict:
    db = SessionLocal()
    try:
        account_id = _retail_account(db, user)
        rows = db.scalars(select(SimorghApiInvoice).where(
            SimorghApiInvoice.billing_account_id == account_id,
        ).order_by(SimorghApiInvoice.number.desc()).limit(100)).all()
        try:
            states = _verified_invoice_documents(db, rows)
        except PurchaseRefused as error:
            raise HTTPException(status_code=503, detail="invoice_unavailable") from error
        return {"invoices": [{"id": row.id, "number": f"SIM-{row.number:07d}",
                              "issued_at": row.issued_at.isoformat(),
                              "currency": row.snapshot.get("currency"),
                              "payment_state": ("reconciliation_required" if states[row.id] == "refunded"
                                                else "paid"),
                              "gross_minor": str(row.snapshot.get("gross_minor"))}
                             for row in rows]}
    finally:
        db.close()


@router.get("/invoices/{invoice_id}/download")
@invoice_read_router.get("/invoices/{invoice_id}/download")
async def download_invoice(invoice_id: str, user: dict = Depends(get_current_user)) -> Response:
    if not re.fullmatch(r"sai_[a-f0-9]{32}", invoice_id):
        raise HTTPException(status_code=404, detail="invoice_not_found")
    db = SessionLocal()
    try:
        account_id = _retail_account(db, user)
        row = db.scalar(select(SimorghApiInvoice).where(
            SimorghApiInvoice.id == invoice_id,
            SimorghApiInvoice.billing_account_id == account_id,
        ))
        if row is None:
            raise HTTPException(status_code=404, detail="invoice_not_found")
        try:
            states = _verified_invoice_documents(db, [row])
            html = _invoice_html(row, payment_reversed=states[row.id] == "refunded")
        except PurchaseRefused as error:
            raise HTTPException(status_code=503, detail="invoice_unavailable") from error
        return Response(html, media_type="text/html; charset=utf-8", headers={
            "Content-Disposition": f'attachment; filename="SIM-{row.number:07d}.html"',
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; base-uri 'none'; form-action 'none'",
        })
    finally:
        db.close()


@router.post("/checkout")
async def checkout(body: CheckoutRequest, user: dict = Depends(get_current_user)) -> dict:
    if not mollie_client.is_configured():
        raise HTTPException(status_code=503, detail="simorgh_checkout_unavailable")
    webhook = f"{_public_base_url()}/v1/usage/simorgh/webhook/mollie"
    if unreachable_webhook_reason(webhook):
        raise HTTPException(status_code=503, detail="simorgh_checkout_unavailable")
    seller_identity = _seller_billing_identity()
    db = SessionLocal()
    try:
        account_id = _retail_account(db, user)
        try:
            with payment_effect_permit(db):
                pass
            purchase, replayed = stage_purchase(
                db, billing_account_id=account_id, payer_user_id=user["user_id"],
                amount_minor=body.amount_minor, idempotency_key=body.idempotency_key,
                buyer_identity=body.billing_identity, seller_identity=seller_identity,
            )
            if (purchase.commercial_version_id != body.price_version_id
                    or purchase.tax_policy_version_id != body.tax_policy_version_id
                    or purchase.gross_minor != body.gross_minor):
                db.rollback()
                raise HTTPException(status_code=409, detail="simorgh_quote_changed")
            db.commit()
            require_purchase_account_open(db, billing_account_id=account_id)
        except (EffectKillSwitchRefused, PurchaseRefused) as error:
            db.rollback()
            raise HTTPException(status_code=503, detail="simorgh_checkout_unavailable") from error
        if replayed and purchase.provider_payment_id:
            if purchase.state != "pending":
                return {"purchase_id": purchase.id, "state": purchase.state,
                        "checkout_url": None}
            if not _payment_writer_ready():
                raise HTTPException(status_code=503, detail="simorgh_payment_outcome_unknown")
            try:
                payment = await mollie_client.get_payment(purchase.provider_payment_id)
                _require_matching_payment(payment, purchase)
                if payment.status == "open":
                    if payment.refunded_cents or payment.charged_back_cents:
                        raise mollie_client.MollieError("open payment has reversal evidence")
                    checkout_url = _verified_checkout_url(payment, purchase)
                    return {"purchase_id": purchase.id, "state": "pending",
                            "checkout_url": checkout_url}
            except mollie_client.MollieError as error:
                raise HTTPException(status_code=503, detail="simorgh_payment_outcome_unknown") from error
            purchase_id = purchase.id
            db.rollback()  # release the runtime account lock before the governed writer locks it
            writer = CommerceAdminSessionLocal()
            try:
                observed, _ = apply_verified_payment(writer, payment=payment)
                if observed.id != purchase_id or observed.billing_account_id != account_id:
                    raise PurchaseRefused("payment account changed")
                state = observed.state
                if state not in ("paid", "failed", "refunded"):
                    raise PurchaseRefused("payment outcome is not terminal")
                writer.commit()
            except (PurchaseRefused, SQLAlchemyError) as error:
                writer.rollback()
                raise HTTPException(status_code=503, detail="simorgh_payment_outcome_unknown") from error
            finally:
                writer.close()
            return {"purchase_id": purchase_id, "state": state, "checkout_url": None}
        if purchase.state != "pending":
            return {"purchase_id": purchase.id, "state": purchase.state,
                    "checkout_url": None}
        try:
            with payment_effect_permit(db) as authority:
                if _retail_account(db, user) != purchase.billing_account_id:
                    raise PurchaseRefused("purchase account changed")
                payment = await mollie_client.create_payment(
                    amount_cents=purchase.gross_minor,
                    description="Youtab Simorgh API credit",
                    redirect_url=_RETURN_URL, webhook_url=webhook,
                    metadata={"simorgh_purchase_id": purchase.id,
                              "billing_account_id": purchase.billing_account_id},
                    idempotency_key=purchase.id, authority=authority,
                )
                checkout_url = _verified_checkout_url(payment, purchase)
                purchase.provider_payment_id = payment.payment_id
        except (EffectKillSwitchRefused, mollie_client.MollieError, PurchaseRefused) as error:
            # A provider timeout can be an accepted payment. Keep intent pending.
            db.rollback()
            raise HTTPException(status_code=503, detail="simorgh_payment_outcome_unknown") from error
        return {"purchase_id": purchase.id, "state": "pending",
                "checkout_url": checkout_url}
    finally:
        db.close()


@router.post("/webhook/mollie")
async def mollie_webhook(request: Request) -> Response:
    if not _payment_writer_ready():
        return Response(status_code=503)
    try:
        payment_id = str((await request.form()).get("id") or "").strip()
    except Exception:
        return Response(status_code=503)
    if not payment_id:
        return Response(status_code=400)
    try:
        payment = await mollie_client.get_payment(payment_id)
    except (mollie_client.MollieConfigurationError, mollie_client.MollieError):
        return Response(status_code=503)
    db = CommerceAdminSessionLocal()
    try:
        try:
            apply_verified_payment(db, payment=payment)
            db.commit()
        except PurchaseRefused:
            db.rollback()
            return Response(status_code=503)
        return Response(status_code=200)
    finally:
        db.close()


__all__ = ["router"]
