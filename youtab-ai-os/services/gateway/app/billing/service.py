from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

from app.auth import audit
from app.commerce.tax_policy import TaxPolicyError, active_policy, tax_minor_units
from app.db.billing_models import Invoice, InvoiceItem
from app.db.database import SessionLocal
from app.db.plan_models import Plan
from app.db.subscription_models import Subscription
from fastapi import HTTPException


def create_invoice(
    org_id: str,
    product_id: str,
    *,
    actor_user_id: str,
    audit_ctx: dict | None = None,
):
    db = SessionLocal()

    subscription = (
        db.query(Subscription)
        .filter(
            Subscription.org_id == org_id,
            Subscription.product_id == product_id,
            Subscription.active.is_(True),
        )
        .first()
    )

    if not subscription:
        db.close()
        raise HTTPException(status_code=404, detail="subscription_not_found")

    plan = db.query(Plan).filter(Plan.id == subscription.plan_id).first()

    if not plan:
        db.close()
        raise HTTPException(status_code=404, detail="plan_not_found")

    # The ORM returns Decimal for Numeric columns (and Integer on schemas
    # that predate migration 0061). Normalise to Decimal first so billing
    # arithmetic is exact and never mixes float in (Decimal * float raises
    # TypeError; float money silently rounds).
    raw_price = plan.price_monthly
    if raw_price is None:
        db.close()
        raise HTTPException(status_code=503, detail="plan_price_not_configured")
    price = Decimal(str(raw_price))
    subtotal = int((price * 100).quantize(Decimal("1")))  # euro -> cents
    try:
        tax_policy = active_policy(db, product_id=product_id)
    except TaxPolicyError as error:
        db.close()
        raise HTTPException(status_code=503, detail="tax_policy_not_configured") from error
    tax = tax_minor_units(subtotal, tax_policy.vat_basis_points)
    total = subtotal + tax

    invoice_id = str(uuid4())

    invoice = Invoice(
        id=invoice_id,
        org_id=org_id,
        product_id=product_id,
        plan_id=plan.id,
        status="issued",
        currency="EUR",
        subtotal=subtotal,
        tax=tax,
        total=total,
        issued_at=datetime.now(UTC),
        due_at=datetime.now(UTC) + timedelta(days=14),
        active=True,
    )

    item = InvoiceItem(
        id=str(uuid4()),
        invoice_id=invoice_id,
        description=f"{plan.name} subscription for {product_id}",
        quantity=1,
        unit_price=subtotal,
        total=subtotal,
    )

    db.add(invoice)
    db.add(item)
    ctx = audit_ctx or {}
    audit.record(
        db,
        kind="invoice_issued",
        org_id=org_id,
        user_id=None,
        actor_user_id=actor_user_id,
        payload={
            "invoice_id": invoice_id,
            "product_id": product_id,
            "plan_id": plan.id,
            "subtotal_minor": subtotal,
            "tax_minor": tax,
            "total_minor": total,
            "tax_policy_version": tax_policy.version,
            "vat_basis_points": tax_policy.vat_basis_points,
        },
        ip_address=ctx.get("ip"),
        user_agent=ctx.get("ua"),
        request_id=ctx.get("request_id"),
        commit=False,
        strict=True,
    )
    db.commit()

    result = {
        "invoice_id": invoice.id,
        "org_id": invoice.org_id,
        "product_id": invoice.product_id,
        "plan_id": invoice.plan_id,
        "status": invoice.status,
        "currency": invoice.currency,
        "subtotal": invoice.subtotal,
        "tax": invoice.tax,
        "total": invoice.total,
        "issued_at": invoice.issued_at.isoformat(),
        "due_at": invoice.due_at.isoformat(),
    }

    db.close()
    return result


def list_invoices(org_id: str | None = None):
    db = SessionLocal()

    query = db.query(Invoice)

    if org_id:
        query = query.filter(Invoice.org_id == org_id)

    invoices = query.all()

    result = [
        {
            "id": x.id,
            "org_id": x.org_id,
            "product_id": x.product_id,
            "plan_id": x.plan_id,
            "status": x.status,
            "currency": x.currency,
            "subtotal": x.subtotal,
            "tax": x.tax,
            "total": x.total,
            "issued_at": x.issued_at.isoformat() if x.issued_at else None,
            "due_at": x.due_at.isoformat() if x.due_at else None,
            "paid_at": x.paid_at.isoformat() if x.paid_at else None,
        }
        for x in invoices
    ]

    db.close()
    return result
