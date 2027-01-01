from __future__ import annotations

from datetime import UTC, datetime

import pytest
from app.billing import service
from app.db.billing_models import Invoice
from app.db.commerce_tax_models import CommerceTaxPolicyVersion
from app.db.database import Base
from app.db.model_registry import register_all_models
from app.db.plan_models import Plan
from app.db.subscription_models import Subscription
from app.db.user_models import AuthAuditLog
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


def test_invoice_uses_active_owner_tax_policy_and_audits_same_commit(monkeypatch):
    register_all_models()
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    db = factory()
    now = datetime.now(UTC)
    db.add(Plan(id="plan-pro", product_id="youtab", name="Pro", price_monthly="10.00"))
    db.add(
        Subscription(
            id="sub-1", org_id="org-1", product_id="youtab", plan_id="plan-pro", active=True
        )
    )
    db.add(
        CommerceTaxPolicyVersion(
            id="tax-v1",
            product_id="youtab",
            version=1,
            vat_basis_points=900,
            effective_from=now,
            effective_until=None,
            status="enabled",
            provenance_ref="owner/test",
            created_at=now,
        )
    )
    db.commit()
    db.close()
    monkeypatch.setattr(service, "SessionLocal", factory)

    result = service.create_invoice(
        "org-1", "youtab", actor_user_id="owner", audit_ctx={"request_id": "req-1"}
    )
    verify = factory()
    try:
        invoice = verify.query(Invoice).one()
        event = verify.query(AuthAuditLog).filter(AuthAuditLog.kind == "invoice_issued").one()
        assert result["subtotal"] == 1000
        assert result["tax"] == 90
        assert result["total"] == 1090
        assert invoice.tax == 90
        assert '"tax_policy_version": 1' in event.payload
        assert '"vat_basis_points": 900' in event.payload
    finally:
        verify.close()
        engine.dispose()


def test_invoice_refuses_plan_without_owner_configured_price(monkeypatch):
    register_all_models()
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    db = factory()
    db.add(Plan(id="plan-unpriced", product_id="youtab", name="Unpriced"))
    db.add(
        Subscription(
            id="sub-unpriced",
            org_id="org-unpriced",
            product_id="youtab",
            plan_id="plan-unpriced",
            active=True,
        )
    )
    db.commit()
    db.close()
    monkeypatch.setattr(service, "SessionLocal", factory)

    with pytest.raises(HTTPException) as refusal:
        service.create_invoice("org-unpriced", "youtab", actor_user_id="owner")
    assert refusal.value.status_code == 503
    assert refusal.value.detail == "plan_price_not_configured"

    verify = factory()
    try:
        assert verify.query(Invoice).count() == 0
        assert verify.query(AuthAuditLog).filter(AuthAuditLog.kind == "invoice_issued").count() == 0
    finally:
        verify.close()
        engine.dispose()
