from __future__ import annotations

from datetime import UTC, datetime

import pytest
from app.auth.dependencies import get_current_user
from app.commerce.routes import router as commerce_router
from app.commerce.tax_policy import TaxPolicyError, active_policy, publish_policy, tax_minor_units
from app.db.commerce_tax_models import CommerceTaxPolicyVersion
from app.db.user_models import ROLE_SUPER_ADMIN
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture()
def db():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    CommerceTaxPolicyVersion.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_owner_tax_policy_is_versioned_and_previous_rate_is_retained(db):
    first = publish_policy(
        db,
        product_id="youtab",
        vat_basis_points=2100,
        actor_user_id="owner",
        reason="initial VAT",
    )
    db.commit()
    second = publish_policy(
        db,
        product_id="youtab",
        vat_basis_points=900,
        actor_user_id="owner",
        reason="approved VAT change",
    )
    db.commit()
    rows = (
        db.execute(select(CommerceTaxPolicyVersion).order_by(CommerceTaxPolicyVersion.version))
        .scalars()
        .all()
    )
    assert rows == [first, second]
    assert first.status == "retired"
    assert first.effective_until == second.effective_from
    assert active_policy(db, product_id="youtab").vat_basis_points == 900


def test_tax_uses_integer_minor_units_and_half_up_rounding():
    assert tax_minor_units(1000, 2100) == 210
    assert tax_minor_units(1, 5000) == 1
    assert tax_minor_units(1000, 0) == 0
    with pytest.raises(TaxPolicyError):
        tax_minor_units(-1, 2100)


def test_unchanged_tax_rate_is_refused(db):
    now = datetime.now(UTC)
    publish_policy(
        db,
        product_id="youtab",
        vat_basis_points=2100,
        actor_user_id="owner",
        reason="initial VAT",
        now=now,
    )
    db.commit()
    with pytest.raises(TaxPolicyError, match="unchanged"):
        publish_policy(
            db,
            product_id="youtab",
            vat_basis_points=2100,
            actor_user_id="owner",
            reason="duplicate",
            now=now,
        )


def test_tax_publish_refuses_owner_without_fresh_pricing_step_up():
    app = FastAPI()
    app.include_router(commerce_router)
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "owner",
        "username": "owner",
        "role": ROLE_SUPER_ADMIN,
        "tenant_id": "platform",
    }
    response = TestClient(app, raise_server_exceptions=False).post(
        "/v1/superadmin/commerce/tax-policy/publish",
        json={"vat_basis_points": 2100, "reason": "test"},
    )
    assert response.status_code in {401, 403}


def test_simorgh_api_tax_owner_route_is_separate_from_subscription_vat(db, monkeypatch):
    from app.commerce import routes
    from app.commerce.tax_policy import SIMORGH_API_TAX_PRODUCT_ID

    publish_policy(db, product_id="youtab", vat_basis_points=2100,
                   actor_user_id="owner", reason="subscription tax")
    db.commit()
    factory = sessionmaker(bind=db.bind)
    monkeypatch.setattr(routes, "SessionLocal", factory)
    monkeypatch.setattr(routes, "CommerceAdminSessionLocal", factory)
    monkeypatch.setattr(routes, "_require_commerce_writer_configured", lambda: None)
    monkeypatch.setattr(routes.audit, "record", lambda *_a, **_kw: None)
    monkeypatch.setattr("app.auth.step_up_dep.verify_step_up_token", lambda *_a, **_kw: None)
    app = FastAPI()
    app.include_router(commerce_router)
    principal = {"user_id": "owner", "role": ROLE_SUPER_ADMIN, "tenant_id": "platform"}
    app.dependency_overrides[get_current_user] = lambda: principal
    with TestClient(app) as client:
        no_step_up = client.post("/v1/superadmin/commerce/simorgh-tax-policy/publish",
                                 json={"vat_basis_points": 900, "reason": "API tax"})
        assert no_step_up.status_code in {401, 403}
        response = client.post("/v1/superadmin/commerce/simorgh-tax-policy/publish",
                               json={"vat_basis_points": 900, "reason": "API tax"},
                               headers={"X-Step-Up-Token": "fixture"})
        assert response.status_code == 200
        assert response.json()["vat_basis_points"] == 900
        assert client.get("/v1/superadmin/commerce/simorgh-tax-policy").json()[0]["vat_basis_points"] == 900
        assert client.get("/v1/superadmin/commerce/tax-policy").json()[0]["vat_basis_points"] == 2100
        assert client.post("/v1/superadmin/commerce/simorgh-tax-policy/publish",
                           json={"vat_basis_points": 10001, "reason": "bad tax"},
                           headers={"X-Step-Up-Token": "fixture"}).status_code == 422
        principal["role"] = "viewer"
        assert client.get("/v1/superadmin/commerce/simorgh-tax-policy").status_code == 403
    assert active_policy(db, product_id=SIMORGH_API_TAX_PRODUCT_ID).vat_basis_points == 900
    assert tax_minor_units(1000, 900) == 90
