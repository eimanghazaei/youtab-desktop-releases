"""Freeze an account-bound Simorgh purchase before any payment-provider effect."""

from __future__ import annotations

import hashlib
import json
import re
import uuid

from app.agent_call_wallet.mollie_client import MolliePayment
from app.commerce.admin_service import PRODUCT_ID
from app.commerce.catalogue import CommerceRefused, retail_for_entitlement
from app.commerce.contracts import SUPPORTED_CURRENCIES, offering_digest
from app.commerce.tax_policy import SIMORGH_API_TAX_PRODUCT_ID, active_policy, tax_minor_units
from app.db.usage_ledger_models import SimorghApiInvoice, SimorghApiPurchase, UsageCreditFunding
from app.db.user_models import User
from app.usage.binding import AuthorityRefused, resolve_authority
from app.usage.reservation import _lock_account
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

_RETRY_KEY = re.compile(r"\A[A-Za-z0-9._:-]{8,128}\Z")
_MAX_INTEGER = 9_223_372_036_854_775_807


class PurchaseRefused(ValueError):  # noqa: N818 - refused financial operation
    pass


class BillingIdentity(BaseModel):
    """Customer-supplied or operator-configured invoice identity, frozen at purchase."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=2, max_length=200)
    address_line1: str = Field(min_length=3, max_length=200)
    postal_code: str = Field(min_length=2, max_length=32)
    city: str = Field(min_length=2, max_length=100)
    country_code: str = Field(pattern=r"^[A-Z]{2}$")
    email: str = Field(pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$", max_length=254)
    vat_id: str | None = Field(default=None, max_length=40)
    registration_id: str | None = Field(default=None, max_length=40)

    @field_validator("name", "address_line1", "postal_code", "city", "email", "vat_id", "registration_id")
    @classmethod
    def no_control_characters(cls, value: str | None) -> str | None:
        if value is not None and any(ord(char) < 32 or ord(char) == 127 for char in value):
            raise ValueError("billing identity contains control characters")
        return value


def require_purchase_account_open(db: Session, *, billing_account_id: str) -> None:
    """Keep a reversed account from accepting more unusable customer money."""
    _lock_account(db, product_id=PRODUCT_ID, billing_account_id=billing_account_id)
    if db.scalar(select(SimorghApiPurchase.id).where(
        SimorghApiPurchase.billing_account_id == billing_account_id,
        SimorghApiPurchase.state == "refunded",
    ).limit(1)):
        raise PurchaseRefused("customer payment reversal requires reconciliation")


def stage_purchase(
    db: Session, *, billing_account_id: str, payer_user_id: str,
    amount_minor: int, idempotency_key: str,
    buyer_identity: BillingIdentity, seller_identity: BillingIdentity,
) -> tuple[SimorghApiPurchase, bool]:
    """Return one pending intent; caller commits it before invoking Mollie."""
    if not billing_account_id or len(billing_account_id) > 64 or not payer_user_id or len(payer_user_id) > 64:
        raise PurchaseRefused("account or payer is invalid")
    if not isinstance(idempotency_key, str) or not _RETRY_KEY.fullmatch(idempotency_key):
        raise PurchaseRefused("idempotency key is invalid")
    if type(amount_minor) is not int or not 0 < amount_minor <= 9_000_000_000_000:
        raise PurchaseRefused("purchase amount is invalid")
    if not isinstance(buyer_identity, BillingIdentity) or not isinstance(seller_identity, BillingIdentity):
        raise PurchaseRefused("billing identity is required")
    try:
        buyer_identity = BillingIdentity.model_validate(buyer_identity.model_dump())
        seller_identity = BillingIdentity.model_validate(seller_identity.model_dump())
    except ValidationError as error:
        raise PurchaseRefused("billing identity is invalid") from error
    if not seller_identity.vat_id or not seller_identity.registration_id:
        raise PurchaseRefused("seller legal identity is incomplete")
    if buyer_identity.country_code != seller_identity.country_code:
        raise PurchaseRefused("cross-border VAT treatment is not configured")

    buyer_snapshot = buyer_identity.model_dump(exclude_none=True)
    seller_snapshot = seller_identity.model_dump(exclude_none=True)

    require_purchase_account_open(db, billing_account_id=billing_account_id)
    payer = db.scalar(select(User.id).where(
        User.id == payer_user_id, User.org_id == billing_account_id, User.active.is_(True),
    ))
    if payer is None:
        raise PurchaseRefused("payer does not own an active account")

    fingerprint = hashlib.sha256(
        json.dumps([billing_account_id, payer_user_id, amount_minor,
                    buyer_snapshot, seller_snapshot], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    existing = db.scalar(select(SimorghApiPurchase).where(
        SimorghApiPurchase.billing_account_id == billing_account_id,
        SimorghApiPurchase.idempotency_key == idempotency_key,
    ))
    if existing is not None:
        if existing.request_fingerprint != fingerprint:
            raise PurchaseRefused("idempotency key conflicts with another purchase")
        return existing, True

    now = db.execute(text("SELECT clock_timestamp()")).scalar_one()
    try:
        authority = resolve_authority(
            db, billing_account_id=billing_account_id, product_id=PRODUCT_ID, now=now,
        )
        offering = retail_for_entitlement(
            db, product_id=PRODUCT_ID, entitlement_version_id=authority.entitlement_version_id,
        )
        tax = active_policy(db, product_id=SIMORGH_API_TAX_PRODUCT_ID, now=now)
    except (AuthorityRefused, CommerceRefused, ValueError) as error:
        raise PurchaseRefused("published purchase policy is unavailable") from error
    tariff = offering.document.simorgh_usage_tariff
    if tariff is None or tariff.currency != "EUR":
        # The existing Mollie client accepts EUR cents; other currency offers
        # require an explicitly reviewed provider payment adapter.
        raise PurchaseRefused("published purchase currency is unavailable")
    minor_scale = 10 ** SUPPORTED_CURRENCIES[tariff.currency]
    numerator = amount_minor * tariff.units_per_major
    if numerator % minor_scale:
        raise PurchaseRefused("purchase currency precision is incompatible")
    vat = tax_minor_units(amount_minor, tax.vat_basis_points)
    gross = amount_minor + vat
    credit = numerator // minor_scale
    if gross > _MAX_INTEGER or credit > _MAX_INTEGER:
        raise PurchaseRefused("purchase amount exceeds ledger capacity")

    purchase = SimorghApiPurchase(
        id=f"sap_{uuid.uuid4().hex}", billing_account_id=billing_account_id,
        payer_user_id=payer_user_id, idempotency_key=idempotency_key,
        request_fingerprint=fingerprint, commercial_version_id=offering.version_id,
        commercial_digest=offering_digest(offering.document),
        tax_policy_version_id=tax.id, vat_basis_points=tax.vat_basis_points,
        currency=tariff.currency, minor_units_per_major=minor_scale,
        credit_units_per_major=tariff.units_per_major, net_minor=amount_minor,
        vat_minor=vat, gross_minor=gross, credit_units=credit, state="pending",
        buyer_billing_identity=buyer_snapshot, seller_billing_identity=seller_snapshot,
        created_at=now,
    )
    db.add(purchase)
    db.flush()
    return purchase, False


def apply_verified_payment(db: Session, *, payment: MolliePayment) -> tuple[SimorghApiPurchase, bool]:
    """Post one existing-ledger receipt from a Mollie GET result; caller commits."""
    purchase_id = payment.metadata.get("simorgh_purchase_id") if isinstance(payment.metadata, dict) else None
    if not isinstance(purchase_id, str) or not re.fullmatch(r"sap_[a-f0-9]{32}", purchase_id):
        raise PurchaseRefused("payment purchase binding is invalid")
    purchase = db.scalar(select(SimorghApiPurchase).where(SimorghApiPurchase.id == purchase_id))
    if purchase is None:
        raise PurchaseRefused("payment purchase binding is unknown")
    _lock_account(db, product_id=PRODUCT_ID, billing_account_id=purchase.billing_account_id)
    purchase = db.scalar(select(SimorghApiPurchase).where(
        SimorghApiPurchase.id == purchase_id,
    ).with_for_update().execution_options(populate_existing=True))
    if (
        payment.metadata.get("billing_account_id") != purchase.billing_account_id
        or not re.fullmatch(r"tr_[A-Za-z0-9]{1,64}", payment.payment_id)
        or purchase.provider_payment_id not in (None, payment.payment_id)
        or payment.currency != purchase.currency
        or payment.amount_cents != purchase.gross_minor
    ):
        raise PurchaseRefused("payment evidence does not match frozen purchase")
    if (type(payment.refunded_cents) is not int or type(payment.charged_back_cents) is not int
            or payment.refunded_cents < 0 or payment.charged_back_cents < 0
            or payment.refunded_cents + payment.charged_back_cents > purchase.gross_minor
            or payment.refunded_cents < purchase.refunded_minor
            or payment.charged_back_cents < purchase.charged_back_minor):
        raise PurchaseRefused("payment reversal evidence is inconsistent")
    source_ref = f"mollie:{payment.payment_id}"
    receipt = db.scalar(select(UsageCreditFunding).where(UsageCreditFunding.source_ref == source_ref))
    invoice = db.scalar(select(SimorghApiInvoice).where(SimorghApiInvoice.purchase_id == purchase.id))
    if payment.refunded_cents or payment.charged_back_cents:
        purchase.provider_payment_id = payment.payment_id
        purchase.state = "refunded"
        if (payment.refunded_cents != purchase.refunded_minor
                or payment.charged_back_cents != purchase.charged_back_minor
                or purchase.reversal_observed_at is None):
            purchase.reversal_observed_at = db.execute(text("SELECT clock_timestamp()")).scalar_one()
        purchase.refunded_minor = payment.refunded_cents
        purchase.charged_back_minor = payment.charged_back_cents
        db.flush()
        return purchase, False
    if purchase.state == "pending" and payment.is_terminal_unpaid:
        purchase.provider_payment_id = payment.payment_id
        purchase.state = "failed"
        db.flush()
        return purchase, False
    if purchase.state == "paid":
        if (receipt is None or receipt.billing_account_id != purchase.billing_account_id
                or receipt.product_id != PRODUCT_ID or receipt.currency != purchase.currency
                or receipt.units_per_major != purchase.credit_units_per_major
                or receipt.source_kind != "verified_payment"
                or receipt.amount_units != purchase.credit_units):
            raise PurchaseRefused("paid purchase has no matching funding receipt")
        if (invoice is None or invoice.billing_account_id != purchase.billing_account_id
                or invoice.snapshot.get("payment_id") != payment.payment_id
                or invoice.snapshot.get("gross_minor") != purchase.gross_minor):
            raise PurchaseRefused("paid purchase has no matching invoice")
        if not payment.is_paid:
            purchase.state = "refunded"
            purchase.reversal_observed_at = db.execute(text("SELECT clock_timestamp()")).scalar_one()
            db.flush()
            return purchase, False
        return purchase, True
    if purchase.state != "pending" or receipt is not None or invoice is not None or not payment.is_paid:
        raise PurchaseRefused("payment is not eligible for funding")
    purchase.provider_payment_id = payment.payment_id
    purchase.state = "paid"
    purchase.paid_at = db.execute(text("SELECT clock_timestamp()")).scalar_one()
    db.add(UsageCreditFunding(
        id=f"ucf_{uuid.uuid4().hex}", billing_account_id=purchase.billing_account_id,
        product_id=PRODUCT_ID, currency=purchase.currency,
        units_per_major=purchase.credit_units_per_major,
        amount_units=purchase.credit_units, source_kind="verified_payment",
        source_ref=source_ref, authorized_by=purchase.payer_user_id,
        created_at=purchase.paid_at,
    ))
    db.flush()
    db.execute(text("SELECT pg_advisory_xact_lock(5459278, 1)"))
    number = (db.scalar(select(func.max(SimorghApiInvoice.number))) or 0) + 1
    snapshot = {
        "number": f"SIM-{number:07d}", "service": "Youtab Simorgh API credit",
        "seller": purchase.seller_billing_identity, "buyer": purchase.buyer_billing_identity,
        "payment_id": payment.payment_id, "currency": purchase.currency,
        "minor_units_per_major": purchase.minor_units_per_major,
        "net_minor": purchase.net_minor, "vat_minor": purchase.vat_minor,
        "gross_minor": purchase.gross_minor, "vat_basis_points": purchase.vat_basis_points,
        "commercial_version_id": purchase.commercial_version_id,
        "commercial_digest": purchase.commercial_digest,
        "tax_policy_version_id": purchase.tax_policy_version_id,
        "issued_at": purchase.paid_at.isoformat(),
    }
    db.add(SimorghApiInvoice(
        id=f"sai_{uuid.uuid4().hex}", purchase_id=purchase.id,
        billing_account_id=purchase.billing_account_id, number=number,
        snapshot=snapshot, issued_at=purchase.paid_at,
    ))
    db.flush()
    return purchase, False


__all__ = ["BillingIdentity", "PurchaseRefused", "apply_verified_payment",
           "require_purchase_account_open", "stage_purchase"]
