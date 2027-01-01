"""A quote combines published account rates and API VAT without posting credit."""

from types import SimpleNamespace

import pytest
from app.auth.dependencies import get_current_user
from app.commerce.tax_policy import TaxPolicyError
from app.db.usage_ledger_models import UsageCreditFunding
from app.usage import routes
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from .harness import POSTGRES_ONLY, authority_of
from .test_simorgh_retail_code_settlement import _hold

pytestmark = POSTGRES_ONLY


@pytest.fixture
def quote_sessions(monkeypatch, sessions):
    monkeypatch.setattr(routes, "SessionLocal", sessions)
    monkeypatch.setattr(routes, "require_active_account_session", lambda db, *, user: "active")
    monkeypatch.setattr(routes, "resolve_authority", lambda db, **kwargs: authority_of(db))
    monkeypatch.setattr(routes, "active_tax_policy", lambda db, **kwargs: SimpleNamespace(
        id="vat-version-1", vat_basis_points=2100,
    ))
    monkeypatch.setattr("app.usage.payment_routes.checkout_available", lambda: False)


async def test_quote_adds_vat_once_and_credits_only_net(db, sessions, quote_sessions, monkeypatch):
    account, _, _, _ = await _hold(db, sessions)
    funding_before = db.scalar(select(func.count(UsageCreditFunding.id)).where(
        UsageCreditFunding.billing_account_id == account))
    quote = routes._simorgh_quote(
        {"tenant_id": account, "user_id": "user-1", "role": "tenant_admin", "session_id": "active"},
        100_000,
    )
    assert quote["currency"] == "EUR"
    assert quote["minor_units_per_major"] == "100"
    assert (quote["net_minor"], quote["vat_minor"], quote["gross_minor"]) == (
        "100000", "21000", "121000",
    )
    assert quote["credit_units"] == "1000000000"
    assert quote["credit_units_per_major"] == "1000000"
    assert quote["vat_basis_points"] == 2100
    assert quote["tax_policy_version_id"] == "vat-version-1"
    assert quote["price_version_id"]
    assert quote["checkout_available"] is False
    monkeypatch.setattr("app.usage.payment_routes.checkout_available", lambda: True)
    enabled = routes._simorgh_quote(
        {"tenant_id": account, "user_id": "user-1", "role": "tenant_admin", "session_id": "active"},
        100_000,
    )
    assert enabled["checkout_available"] is True
    assert enabled["gross_minor"] == quote["gross_minor"]
    monkeypatch.setattr(routes, "active_tax_policy", lambda db, **kwargs: SimpleNamespace(
        id="vat-version-2", vat_basis_points=729,
    ))
    revised = routes._simorgh_quote(
        {"tenant_id": account, "user_id": "user-1", "role": "tenant_admin", "session_id": "active"},
        100_000,
    )
    assert revised["vat_minor"] == "7290"
    assert revised["credit_units"] == quote["credit_units"]
    assert revised["tax_policy_version_id"] == "vat-version-2"
    db.expire_all()
    assert db.scalar(select(func.count(UsageCreditFunding.id)).where(
        UsageCreditFunding.billing_account_id == account)) == funding_before


async def test_quote_refuses_missing_vat_or_unauthorized_member(db, sessions, quote_sessions, monkeypatch):
    account, _, _, _ = await _hold(db, sessions)
    user = {"tenant_id": account, "user_id": "user-1", "role": "tenant_admin", "session_id": "active"}
    monkeypatch.setattr(routes, "active_tax_policy", lambda db, **kwargs: (_ for _ in ()).throw(
        TaxPolicyError("no active VAT")))
    with pytest.raises(HTTPException) as missing:
        routes._simorgh_quote(user, 100)
    assert missing.value.status_code == 503
    with pytest.raises(HTTPException) as viewer:
        routes._simorgh_quote(user | {"role": "viewer"}, 100)
    assert viewer.value.status_code == 403


async def test_quote_refuses_published_offer_without_retail_tariff(db, sessions, quote_sessions, monkeypatch):
    account, _, _, _ = await _hold(db, sessions)
    monkeypatch.setattr(routes, "retail_for_entitlement", lambda db, **kwargs: SimpleNamespace(
        document=SimpleNamespace(simorgh_usage_tariff=None),
    ))
    with pytest.raises(HTTPException) as missing:
        routes._simorgh_quote(
            {"tenant_id": account, "user_id": "user-1", "role": "tenant_admin", "session_id": "active"}, 100,
        )
    assert missing.value.status_code == 503


def test_quote_http_refuses_anonymous_and_invalid_minor_amount():
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        assert client.post("/v1/usage/simorgh/quote", json={"amount_minor": 100}).status_code == 401
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "customer", "user_id": "user", "role": "tenant_admin", "session_id": "active",
    }
    with TestClient(app) as client:
        assert client.post("/v1/usage/simorgh/quote", json={"amount_minor": 0}).status_code == 422
        assert client.post("/v1/usage/simorgh/quote", json={"amount_minor": True}).status_code == 422
        assert client.post("/v1/usage/simorgh/quote", json={"amount_minor": "100"}).status_code == 422
