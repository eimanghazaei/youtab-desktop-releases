"""HTTP payment edge refuses unverified or unauthenticated effects."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from app.agent_call_wallet.mollie_client import MollieError, MolliePayment
from app.auth.dependencies import get_current_user
from app.db.usage_ledger_models import SimorghApiInvoice, UsageCreditFunding
from app.usage import payment_routes, purchases
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError

from .test_simorgh_purchase_intent import IDENTITIES, _ready


def _app():
    app = FastAPI()
    app.include_router(payment_routes.router)
    return app


def test_checkout_availability_requires_all_external_effect_prerequisites(monkeypatch):
    monkeypatch.setattr(payment_routes.mollie_client, "is_configured", lambda: False)
    assert payment_routes.checkout_available() is False
    monkeypatch.setattr(payment_routes.mollie_client, "is_configured", lambda: True)
    monkeypatch.setattr(payment_routes, "_payment_writer_ready", lambda: False)
    assert payment_routes.checkout_available() is False
    monkeypatch.setattr(payment_routes, "_payment_writer_ready", lambda: True)
    monkeypatch.setattr(payment_routes, "_seller_billing_identity", lambda: IDENTITIES["seller_identity"])
    monkeypatch.setattr(payment_routes, "_public_base_url", lambda: "http://localhost")
    assert payment_routes.checkout_available() is False
    monkeypatch.setattr(payment_routes, "_public_base_url", lambda: "https://api.youtab.io")
    assert payment_routes.checkout_available() is True
    monkeypatch.setattr(payment_routes, "_payment_writer_ready", lambda: (_ for _ in ()).throw(ValueError()))
    assert payment_routes.checkout_available() is False


def test_checkout_is_closed_without_session_or_payment_configuration(monkeypatch):
    app = _app()
    body = {"amount_minor": 1000, "idempotency_key": "attempt:12345678",
            "price_version_id": "price1", "tax_policy_version_id": "tax1",
            "gross_minor": 1210,
            "billing_identity": IDENTITIES["buyer_identity"].model_dump()}
    with TestClient(app) as client:
        assert client.post("/v1/usage/simorgh/checkout", json=body).status_code == 401
    app.dependency_overrides[get_current_user] = lambda: {"user_id": "u", "tenant_id": "a"}
    monkeypatch.setattr(payment_routes.mollie_client, "is_configured", lambda: False)
    with TestClient(app) as client:
        assert client.post("/v1/usage/simorgh/checkout", json=body).status_code == 503
        assert client.post("/v1/usage/simorgh/checkout", json=body | {"amount_minor": True}).status_code == 422
        assert client.post("/v1/usage/simorgh/checkout", json=body | {"idempotency_key": "x"}).status_code == 422


def test_checkout_refuses_unconfigured_seller_before_any_payment(monkeypatch):
    app = _app()
    app.dependency_overrides[get_current_user] = lambda: {"user_id": "payer", "tenant_id": "account"}
    monkeypatch.setattr(payment_routes.mollie_client, "is_configured", lambda: True)
    monkeypatch.setattr(payment_routes, "_public_base_url", lambda: "https://api.youtab.io")
    for key in ("YOUTAB_LEGAL_NAME", "YOUTAB_LEGAL_ADDRESS_LINE1", "YOUTAB_LEGAL_POSTAL_CODE",
                "YOUTAB_LEGAL_CITY", "YOUTAB_LEGAL_COUNTRY_CODE", "YOUTAB_SUPPORT_EMAIL",
                "YOUTAB_VAT_ID", "YOUTAB_KVK"):
        monkeypatch.delenv(key, raising=False)
    create = Mock()
    monkeypatch.setattr(payment_routes.mollie_client, "create_payment", create)
    with TestClient(app) as client:
        response = client.post("/v1/usage/simorgh/checkout", json={
            "amount_minor": 1000, "idempotency_key": "attempt:identity",
            "price_version_id": "price1", "tax_policy_version_id": "tax1",
            "gross_minor": 1210, "billing_identity": IDENTITIES["buyer_identity"].model_dump(),
        })
    assert response.status_code == 503
    create.assert_not_called()


def test_webhook_fetches_provider_before_funding(monkeypatch):
    app = _app()
    db = Mock()
    payment = MolliePayment(
        payment_id="tr_ABC123", status="paid", amount_cents=12100,
        currency="EUR", checkout_url=None,
        metadata={"simorgh_purchase_id": "sap_" + "1" * 32,
                  "billing_account_id": "account"},
    )
    observed = []

    async def get_payment(payment_id):
        observed.append(payment_id)
        return payment

    def settle(session, *, payment):
        observed.append((session is db, payment.payment_id))
        return SimpleNamespace(state="paid"), False

    monkeypatch.setattr(payment_routes.mollie_client, "get_payment", get_payment)
    monkeypatch.setattr(payment_routes, "apply_verified_payment", settle)
    monkeypatch.setattr(payment_routes, "CommerceAdminSessionLocal", lambda: db)
    with TestClient(app) as client:
        assert client.post("/v1/usage/simorgh/webhook/mollie", data={}).status_code == 400
        assert client.post("/v1/usage/simorgh/webhook/mollie", data={"id": "tr_ABC123"}).status_code == 200
    assert observed == ["tr_ABC123", (True, "tr_ABC123")]
    db.commit.assert_called_once()


def test_webhook_uses_only_configured_payment_writer_in_production(monkeypatch):
    app = _app()
    db = Mock()
    runtime = Mock()
    payment = MolliePayment(
        payment_id="tr_ABC123", status="paid", amount_cents=12100,
        currency="EUR", checkout_url=None,
        metadata={"simorgh_purchase_id": "sap_" + "1" * 32,
                  "billing_account_id": "account"},
    )

    async def get_payment(_payment_id):
        return payment

    def settle(session, *, payment):
        assert session is db and payment.payment_id == "tr_ABC123"
        return SimpleNamespace(state="paid"), False

    monkeypatch.setattr(payment_routes, "get_settings", lambda: SimpleNamespace(
        is_production=True,
        commerce_admin_database_url="postgresql://payment_writer@localhost/owned_test",
        db_commerce_admin_role="payment_writer",
    ))
    monkeypatch.setattr(payment_routes.mollie_client, "get_payment", get_payment)
    monkeypatch.setattr(payment_routes, "apply_verified_payment", settle)
    monkeypatch.setattr(payment_routes, "SessionLocal", runtime)
    monkeypatch.setattr(payment_routes, "CommerceAdminSessionLocal", lambda: db)
    with TestClient(app) as client:
        assert client.post("/v1/usage/simorgh/webhook/mollie",
                           data={"id": "tr_ABC123"}).status_code == 200
    runtime.assert_not_called()
    db.commit.assert_called_once()


def test_webhook_provider_failure_never_commits(monkeypatch):
    app = _app()
    db = Mock()

    async def failed(_payment_id):
        raise MollieError("unavailable")

    monkeypatch.setattr(payment_routes.mollie_client, "get_payment", failed)
    monkeypatch.setattr(payment_routes, "CommerceAdminSessionLocal", lambda: db)
    with TestClient(app) as client:
        assert client.post("/v1/usage/simorgh/webhook/mollie", data={"id": "tr_ABC123"}).status_code == 503
    db.commit.assert_not_called()


@pytest.mark.parametrize("writer_url,role", [
    ("", ""),
    ("not-a-url", "writer"),
    ("postgresql://runtime@localhost/test", "writer"),
])
def test_webhook_refuses_unconfigured_production_writer_before_provider(
    monkeypatch, writer_url, role,
):
    monkeypatch.setattr(payment_routes, "get_settings", lambda: SimpleNamespace(
        is_production=True, commerce_admin_database_url=writer_url,
        db_commerce_admin_role=role,
    ))
    provider = Mock()
    writer = Mock()
    monkeypatch.setattr(payment_routes.mollie_client, "get_payment", provider)
    monkeypatch.setattr(payment_routes, "CommerceAdminSessionLocal", writer)
    with TestClient(_app()) as client:
        assert client.post("/v1/usage/simorgh/webhook/mollie",
                           data={"id": "tr_ABC123"}).status_code == 503
    provider.assert_not_called()
    writer.assert_not_called()


def test_checkout_uses_frozen_gross_and_provider_permit(monkeypatch):
    app = _app()
    app.dependency_overrides[get_current_user] = lambda: {"user_id": "payer", "tenant_id": "account"}
    db = Mock()
    purchase = SimpleNamespace(id="sap_" + "1" * 32, billing_account_id="account",
                               gross_minor=12100, currency="EUR",
                               commercial_version_id="price1", tax_policy_version_id="tax1",
                               provider_payment_id=None, state="pending")
    observed = []

    @contextmanager
    def permit(session):
        assert session is db
        try:
            yield "permitted"
        finally:
            session.commit()

    async def create_payment(**kwargs):
        observed.append(kwargs)
        return MolliePayment(payment_id="tr_ABC123", status="open", amount_cents=12100,
                             currency="EUR", checkout_url="https://www.mollie.com/checkout/test",
                             metadata=kwargs["metadata"])

    monkeypatch.setattr(payment_routes.mollie_client, "is_configured", lambda: True)
    monkeypatch.setattr(payment_routes.mollie_client, "create_payment", create_payment)
    monkeypatch.setattr(payment_routes, "_public_base_url", lambda: "https://api.youtab.io")
    monkeypatch.setattr(payment_routes, "_seller_billing_identity", lambda: IDENTITIES["seller_identity"])
    monkeypatch.setattr(payment_routes, "_retail_account", lambda _db, _user: "account")
    monkeypatch.setattr(payment_routes, "stage_purchase", lambda *_a, **_k: (purchase, False))
    monkeypatch.setattr(payment_routes, "require_purchase_account_open",
                        lambda _db, *, billing_account_id: observed.append(("checked", billing_account_id)))
    monkeypatch.setattr(payment_routes, "payment_effect_permit", permit)
    monkeypatch.setattr(payment_routes, "SessionLocal", lambda: db)
    with TestClient(app) as client:
        response = client.post("/v1/usage/simorgh/checkout", json={
            "amount_minor": 10000, "idempotency_key": "attempt:12345678",
            "price_version_id": "price1", "tax_policy_version_id": "tax1",
            "gross_minor": 12100,
            "billing_identity": IDENTITIES["buyer_identity"].model_dump(),
        })
    assert response.status_code == 200
    assert response.json() == {"purchase_id": purchase.id, "state": "pending",
                               "checkout_url": "https://www.mollie.com/checkout/test"}
    assert len(observed) == 2 and observed[0] == ("checked", "account")
    assert observed[1]["amount_cents"] == 12100
    assert observed[1]["authority"] == "permitted"
    assert observed[1]["webhook_url"] == "https://api.youtab.io/v1/usage/simorgh/webhook/mollie"
    assert observed[1]["metadata"]["billing_account_id"] == "account"
    assert purchase.provider_payment_id == "tr_ABC123"
    assert db.commit.call_count == 3


@pytest.mark.parametrize("replayed", [False, True])
def test_checkout_rechecks_reversal_after_staging_before_provider_or_link(monkeypatch, replayed):
    app = _app()
    app.dependency_overrides[get_current_user] = lambda: {"user_id": "payer", "tenant_id": "account"}
    db = Mock()
    purchase = SimpleNamespace(
        id="sap_" + "1" * 32, billing_account_id="account", gross_minor=12100,
        commercial_version_id="price1", tax_policy_version_id="tax1",
        provider_payment_id="tr_ABC123" if replayed else None, state="pending",
    )

    @contextmanager
    def permit(_session):
        yield "permitted"

    def refused(_session, *, billing_account_id):
        assert billing_account_id == "account"
        raise purchases.PurchaseRefused("customer payment reversal requires reconciliation")

    create, get = Mock(), Mock()
    monkeypatch.setattr(payment_routes.mollie_client, "is_configured", lambda: True)
    monkeypatch.setattr(payment_routes.mollie_client, "create_payment", create)
    monkeypatch.setattr(payment_routes.mollie_client, "get_payment", get)
    monkeypatch.setattr(payment_routes, "_public_base_url", lambda: "https://api.youtab.io")
    monkeypatch.setattr(payment_routes, "_seller_billing_identity", lambda: IDENTITIES["seller_identity"])
    monkeypatch.setattr(payment_routes, "_retail_account", lambda _db, _user: "account")
    monkeypatch.setattr(payment_routes, "stage_purchase", lambda *_a, **_k: (purchase, replayed))
    monkeypatch.setattr(payment_routes, "require_purchase_account_open", refused)
    monkeypatch.setattr(payment_routes, "payment_effect_permit", permit)
    monkeypatch.setattr(payment_routes, "SessionLocal", lambda: db)
    with TestClient(app) as client:
        response = client.post("/v1/usage/simorgh/checkout", json={
            "amount_minor": 10000, "idempotency_key": "attempt:12345678",
            "price_version_id": "price1", "tax_policy_version_id": "tax1",
            "gross_minor": 12100,
            "billing_identity": IDENTITIES["buyer_identity"].model_dump(),
        })
    assert response.status_code == 503
    create.assert_not_called()
    get.assert_not_called()
    db.rollback.assert_called_once()


def test_changed_quote_never_calls_provider(monkeypatch):
    app = _app()
    app.dependency_overrides[get_current_user] = lambda: {"user_id": "payer", "tenant_id": "account"}
    db = Mock()
    purchase = SimpleNamespace(commercial_version_id="current", tax_policy_version_id="tax1",
                               gross_minor=12100)

    @contextmanager
    def permit(_session):
        yield "permitted"

    provider = Mock()
    monkeypatch.setattr(payment_routes.mollie_client, "is_configured", lambda: True)
    monkeypatch.setattr(payment_routes.mollie_client, "create_payment", provider)
    monkeypatch.setattr(payment_routes, "_public_base_url", lambda: "https://api.youtab.io")
    monkeypatch.setattr(payment_routes, "_seller_billing_identity", lambda: IDENTITIES["seller_identity"])
    monkeypatch.setattr(payment_routes, "_retail_account", lambda _db, _user: "account")
    monkeypatch.setattr(payment_routes, "stage_purchase", lambda *_a, **_k: (purchase, False))
    monkeypatch.setattr(payment_routes, "require_purchase_account_open", lambda *_a, **_k: None)
    monkeypatch.setattr(payment_routes, "payment_effect_permit", permit)
    monkeypatch.setattr(payment_routes, "SessionLocal", lambda: db)
    with TestClient(app) as client:
        result = client.post("/v1/usage/simorgh/checkout", json={
            "amount_minor": 10000, "idempotency_key": "attempt:12345678",
            "price_version_id": "older", "tax_policy_version_id": "tax1",
            "gross_minor": 12100,
            "billing_identity": IDENTITIES["buyer_identity"].model_dump(),
        })
    assert result.status_code == 409
    db.rollback.assert_called_once()
    provider.assert_not_called()


def test_checkout_replay_returns_only_provider_verified_link(monkeypatch):
    app = _app()
    app.dependency_overrides[get_current_user] = lambda: {"user_id": "payer", "tenant_id": "account"}
    db = Mock()
    purchase = SimpleNamespace(id="sap_" + "1" * 32, billing_account_id="account",
                               gross_minor=12100, currency="EUR",
                               commercial_version_id="price1", tax_policy_version_id="tax1",
                               provider_payment_id="tr_ABC123", state="pending")

    @contextmanager
    def permit(_session):
        yield "permitted"

    async def get_payment(_payment_id):
        return MolliePayment(payment_id="tr_ABC123", status="open", amount_cents=12100,
                             currency="EUR", checkout_url="https://www.mollie.com/checkout/retry",
                             metadata={"simorgh_purchase_id": purchase.id,
                                       "billing_account_id": "account"})

    create = Mock()
    monkeypatch.setattr(payment_routes.mollie_client, "is_configured", lambda: True)
    monkeypatch.setattr(payment_routes.mollie_client, "create_payment", create)
    monkeypatch.setattr(payment_routes.mollie_client, "get_payment", get_payment)
    monkeypatch.setattr(payment_routes, "_public_base_url", lambda: "https://api.youtab.io")
    monkeypatch.setattr(payment_routes, "_seller_billing_identity", lambda: IDENTITIES["seller_identity"])
    monkeypatch.setattr(payment_routes, "_retail_account", lambda _db, _user: "account")
    monkeypatch.setattr(payment_routes, "stage_purchase", lambda *_a, **_k: (purchase, True))
    monkeypatch.setattr(payment_routes, "require_purchase_account_open", lambda *_a, **_k: None)
    monkeypatch.setattr(payment_routes, "payment_effect_permit", permit)
    monkeypatch.setattr(payment_routes, "SessionLocal", lambda: db)
    body = {"amount_minor": 10000, "idempotency_key": "attempt:12345678",
            "price_version_id": "price1", "tax_policy_version_id": "tax1", "gross_minor": 12100,
            "billing_identity": IDENTITIES["buyer_identity"].model_dump()}
    with TestClient(app) as client:
        result = client.post("/v1/usage/simorgh/checkout", json=body)
        assert result.status_code == 200
        assert result.json()["checkout_url"] == "https://www.mollie.com/checkout/retry"
        purchase.gross_minor += 1
        assert client.post("/v1/usage/simorgh/checkout", json=body).status_code == 409
        purchase.gross_minor -= 1
        purchase.billing_account_id = "other"
        assert client.post("/v1/usage/simorgh/checkout", json=body).status_code == 503
    create.assert_not_called()


def test_checkout_retry_reconciles_paid_provider_after_missed_callback(monkeypatch):
    app = _app()
    app.dependency_overrides[get_current_user] = lambda: {"user_id": "payer", "tenant_id": "account"}
    runtime, writer = Mock(), Mock()
    purchase = SimpleNamespace(
        id="sap_" + "1" * 32, billing_account_id="account", gross_minor=12100,
        currency="EUR", commercial_version_id="price1", tax_policy_version_id="tax1",
        provider_payment_id="tr_ABC123", state="pending",
    )
    payment = MolliePayment(
        payment_id="tr_ABC123", status="paid", amount_cents=12100,
        currency="EUR", checkout_url=None,
        metadata={"simorgh_purchase_id": purchase.id, "billing_account_id": "account"},
    )
    observed = []

    @contextmanager
    def permit(_session):
        yield "permitted"

    async def get_payment(_payment_id):
        observed.append("provider_get")
        return payment

    def settle(session, *, payment):
        observed.append("writer_apply")
        assert session is writer and payment.payment_id == "tr_ABC123"
        assert runtime.rollback.called  # release the runtime account lock first
        return SimpleNamespace(id=purchase.id, billing_account_id="account", state="paid"), False

    monkeypatch.setattr(payment_routes.mollie_client, "is_configured", lambda: True)
    monkeypatch.setattr(payment_routes.mollie_client, "get_payment", get_payment)
    monkeypatch.setattr(payment_routes, "apply_verified_payment", settle)
    monkeypatch.setattr(payment_routes, "_public_base_url", lambda: "https://api.youtab.io")
    monkeypatch.setattr(payment_routes, "_seller_billing_identity", lambda: IDENTITIES["seller_identity"])
    monkeypatch.setattr(payment_routes, "_retail_account", lambda _db, _user: "account")
    monkeypatch.setattr(payment_routes, "stage_purchase", lambda *_a, **_k: (purchase, True))
    monkeypatch.setattr(payment_routes, "require_purchase_account_open", lambda *_a, **_k: None)
    monkeypatch.setattr(payment_routes, "payment_effect_permit", permit)
    monkeypatch.setattr(payment_routes, "SessionLocal", lambda: runtime)
    monkeypatch.setattr(payment_routes, "CommerceAdminSessionLocal", lambda: writer)
    with TestClient(app) as client:
        response = client.post("/v1/usage/simorgh/checkout", json={
            "amount_minor": 10000, "idempotency_key": "attempt:12345678",
            "price_version_id": "price1", "tax_policy_version_id": "tax1",
            "gross_minor": 12100,
            "billing_identity": IDENTITIES["buyer_identity"].model_dump(),
        })
    assert response.status_code == 200
    assert response.json() == {"purchase_id": purchase.id, "state": "paid", "checkout_url": None}
    assert observed == ["provider_get", "writer_apply"]
    writer.commit.assert_called_once()

    payment.metadata["billing_account_id"] = "foreign"
    with TestClient(app) as client:
        assert client.post("/v1/usage/simorgh/checkout", json={
            "amount_minor": 10000, "idempotency_key": "attempt:12345678",
            "price_version_id": "price1", "tax_policy_version_id": "tax1",
            "gross_minor": 12100,
            "billing_identity": IDENTITIES["buyer_identity"].model_dump(),
        }).status_code == 503
    assert observed == ["provider_get", "writer_apply", "provider_get"]
    writer.commit.assert_called_once()

    payment.metadata["billing_account_id"] = "account"
    writer.commit.side_effect = SQLAlchemyError("writer unavailable")
    with TestClient(app) as client:
        assert client.post("/v1/usage/simorgh/checkout", json={
            "amount_minor": 10000, "idempotency_key": "attempt:12345678",
            "price_version_id": "price1", "tax_policy_version_id": "tax1",
            "gross_minor": 12100,
            "billing_identity": IDENTITIES["buyer_identity"].model_dump(),
        }).status_code == 503
    writer.rollback.assert_called_once()

    writer.commit.side_effect = None
    monkeypatch.setattr(payment_routes, "_payment_writer_ready", lambda: False)
    observed.clear()
    with TestClient(app) as client:
        assert client.post("/v1/usage/simorgh/checkout", json={
            "amount_minor": 10000, "idempotency_key": "attempt:12345678",
            "price_version_id": "price1", "tax_policy_version_id": "tax1",
            "gross_minor": 12100,
            "billing_identity": IDENTITIES["buyer_identity"].model_dump(),
        }).status_code == 503
    assert observed == []


@pytest.mark.parametrize("status,refunded,expected_state,receipts", [
    ("paid", 0, "paid", 1),
    ("failed", 0, "failed", 0),
    ("refunded", 100, "refunded", 0),
    ("authorized", 0, None, 0),
    ("open", 100, None, 0),
])
def test_checkout_retry_posts_only_verified_postgresql_state(
    db, monkeypatch, status, refunded, expected_state, receipts,
):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=1000, idempotency_key="attempt:lost-callback", **IDENTITIES,
    )
    row.provider_payment_id = "tr_LOST123"
    db.flush()
    payment = MolliePayment(
        payment_id="tr_LOST123", status=status, amount_cents=row.gross_minor,
        currency="EUR", checkout_url=None,
        metadata={"simorgh_purchase_id": row.id, "billing_account_id": account},
        refunded_cents=refunded,
    )

    class TransactionProxy:
        def __getattr__(self, name):
            return getattr(db, name)

        def rollback(self):
            pass  # keep the fixture transaction; the mock test checks actual release ordering

        def commit(self):
            db.flush()

        def close(self):
            pass

    @contextmanager
    def permit(_session):
        yield "permitted"

    async def get_payment(_payment_id):
        return payment

    app = _app()
    app.dependency_overrides[get_current_user] = lambda: {"user_id": payer.id, "tenant_id": account}
    monkeypatch.setattr(payment_routes, "SessionLocal", TransactionProxy)
    monkeypatch.setattr(payment_routes, "CommerceAdminSessionLocal", TransactionProxy)
    monkeypatch.setattr(payment_routes, "_retail_account", lambda _db, _user: account)
    monkeypatch.setattr(payment_routes, "_seller_billing_identity", lambda: IDENTITIES["seller_identity"])
    monkeypatch.setattr(payment_routes, "stage_purchase", lambda *_a, **_k: (row, True))
    monkeypatch.setattr(payment_routes, "payment_effect_permit", permit)
    monkeypatch.setattr(payment_routes.mollie_client, "is_configured", lambda: True)
    monkeypatch.setattr(payment_routes.mollie_client, "get_payment", get_payment)
    monkeypatch.setattr(payment_routes, "_public_base_url", lambda: "https://api.youtab.io")
    body = {
        "amount_minor": 1000, "idempotency_key": "attempt:lost-callback",
        "price_version_id": row.commercial_version_id,
        "tax_policy_version_id": row.tax_policy_version_id,
        "gross_minor": row.gross_minor,
        "billing_identity": IDENTITIES["buyer_identity"].model_dump(),
    }
    with TestClient(app) as client:
        for attempt in range(2):
            response = client.post("/v1/usage/simorgh/checkout", json=body)
            if expected_state is None or (expected_state == "refunded" and attempt == 1):
                assert response.status_code == 503
                continue
            assert response.status_code == 200
            assert response.json() == {"purchase_id": row.id, "state": expected_state,
                                       "checkout_url": None}
    assert db.scalar(select(func.count()).select_from(UsageCreditFunding)) == receipts
    assert db.scalar(select(func.count()).select_from(SimorghApiInvoice)) == receipts
    db.rollback()


def test_retry_and_webhook_race_fund_once_with_real_postgresql(
    db, sessions, engine, monkeypatch,
):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=1000, idempotency_key="attempt:retry-webhook-race", **IDENTITIES,
    )
    row.provider_payment_id = "tr_RACE123"
    purchase_id, gross_minor = row.id, row.gross_minor
    db.commit()
    payment = MolliePayment(
        payment_id="tr_RACE123", status="paid", amount_cents=gross_minor,
        currency="EUR", checkout_url=None,
        metadata={"simorgh_purchase_id": purchase_id, "billing_account_id": account},
    )
    provider_barrier = threading.Barrier(2)

    @contextmanager
    def permit(_session):
        yield "permitted"

    async def get_payment(_payment_id):
        assert _payment_id == payment.payment_id
        await asyncio.to_thread(provider_barrier.wait, 10)
        return payment

    app = _app()
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": payer.id, "tenant_id": account,
    }
    monkeypatch.setattr(payment_routes, "SessionLocal", sessions)
    monkeypatch.setattr(payment_routes, "CommerceAdminSessionLocal", sessions)
    monkeypatch.setattr(payment_routes, "_retail_account", lambda _db, _user: account)
    monkeypatch.setattr(payment_routes, "_seller_billing_identity", lambda: IDENTITIES["seller_identity"])
    monkeypatch.setattr(payment_routes, "payment_effect_permit", permit)
    monkeypatch.setattr(payment_routes.mollie_client, "is_configured", lambda: True)
    monkeypatch.setattr(payment_routes.mollie_client, "get_payment", get_payment)
    monkeypatch.setattr(payment_routes, "_public_base_url", lambda: "https://api.youtab.io")
    body = {
        "amount_minor": 1000, "idempotency_key": "attempt:retry-webhook-race",
        "price_version_id": row.commercial_version_id,
        "tax_policy_version_id": row.tax_policy_version_id,
        "gross_minor": gross_minor,
        "billing_identity": IDENTITIES["buyer_identity"].model_dump(),
    }

    def retry():
        with TestClient(app) as client:
            return client.post("/v1/usage/simorgh/checkout", json=body)

    def webhook():
        with TestClient(app) as client:
            return client.post("/v1/usage/simorgh/webhook/mollie", data={"id": payment.payment_id})

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            retry_future = pool.submit(retry)
            webhook_future = pool.submit(webhook)
            retry_response = retry_future.result(timeout=20)
            webhook_response = webhook_future.result(timeout=20)
        assert retry_response.status_code == webhook_response.status_code == 200
        assert retry_response.json() == {
            "purchase_id": purchase_id, "state": "paid", "checkout_url": None,
        }
        assert db.scalar(select(func.count()).select_from(UsageCreditFunding).where(
            UsageCreditFunding.source_ref == "mollie:tr_RACE123",
        )) == 1
        assert db.scalar(select(func.count()).select_from(SimorghApiInvoice).where(
            SimorghApiInvoice.purchase_id == purchase_id,
        )) == 1
    finally:
        db.rollback()
        with engine.begin() as conn:
            conn.execute(text("SET session_replication_role = replica"))
            conn.execute(text("DELETE FROM usage_credit_funding WHERE source_ref = 'mollie:tr_RACE123'"))
            conn.execute(text("DELETE FROM simorgh_api_invoices WHERE purchase_id = :id"), {"id": purchase_id})
            conn.execute(text("DELETE FROM simorgh_api_purchases WHERE id = :id"), {"id": purchase_id})
            conn.execute(text("DELETE FROM commerce_tax_policy_versions WHERE provenance_ref = 'superadmin/owner/purchase-test'"))
            conn.execute(text("SET session_replication_role = origin"))


def test_webhook_http_posts_one_real_postgresql_receipt(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=1000, idempotency_key="attempt:http-payment", **IDENTITIES,
    )
    payment = MolliePayment(
        payment_id="tr_HTTP123", status="paid", amount_cents=row.gross_minor,
        currency="EUR", checkout_url=None,
        metadata={"simorgh_purchase_id": row.id,
                  "billing_account_id": account},
    )

    class TransactionProxy:
        def __getattr__(self, name):
            return getattr(db, name)

        def commit(self):
            db.flush()

        def close(self):
            pass

    async def get_payment(_payment_id):
        return payment

    monkeypatch.setattr(payment_routes, "CommerceAdminSessionLocal", TransactionProxy)
    monkeypatch.setattr(payment_routes.mollie_client, "get_payment", get_payment)
    with TestClient(_app()) as client:
        for _ in range(2):
            assert client.post("/v1/usage/simorgh/webhook/mollie",
                               data={"id": "tr_HTTP123"}).status_code == 200
    assert db.scalar(select(func.count()).select_from(UsageCreditFunding)) == 1
    assert row.state == "paid"
    db.rollback()


def test_invoice_download_is_account_scoped_and_escapes_buyer(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    buyer = IDENTITIES["buyer_identity"].model_copy(update={"name": "<script>alert(1)</script>"})
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=1000, idempotency_key="attempt:invoice-download",
        buyer_identity=buyer, seller_identity=IDENTITIES["seller_identity"],
    )
    payment = MolliePayment(
        payment_id="tr_DOWNLOAD", status="paid", amount_cents=row.gross_minor,
        currency="EUR", checkout_url=None,
        metadata={"simorgh_purchase_id": row.id, "billing_account_id": account},
    )
    purchases.apply_verified_payment(db, payment=payment)
    invoice = db.scalar(select(SimorghApiInvoice).where(SimorghApiInvoice.purchase_id == row.id))

    class TransactionProxy:
        def __getattr__(self, name):
            return getattr(db, name)

        def close(self):
            pass

    app = _app()
    app.dependency_overrides[get_current_user] = lambda: {"user_id": payer.id, "tenant_id": account}
    monkeypatch.setattr(payment_routes, "SessionLocal", TransactionProxy)
    monkeypatch.setattr(payment_routes, "_retail_account", lambda _db, _user: account)
    path = f"/v1/usage/simorgh/invoices/{invoice.id}/download"
    with TestClient(app) as client:
        listing = client.get("/v1/usage/simorgh/invoices")
        assert listing.status_code == 200
        assert listing.json()["invoices"][0]["number"] == "SIM-0000001"
        assert listing.json()["invoices"][0]["payment_state"] == "paid"
        document = client.get(path)
        assert document.status_code == 200
        assert document.headers["content-disposition"] == 'attachment; filename="SIM-0000001.html"'
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in document.text
        assert "<script>" not in document.text
        assert "EUR 12.10" in document.text
        monkeypatch.setattr(payment_routes, "_retail_account", lambda _db, _user: "foreign")
        assert client.get(path).status_code == 404
        assert client.get("/v1/usage/simorgh/invoices").json()["invoices"] == []
    db.rollback()


def test_reversed_purchase_original_invoice_discloses_pending_reconciliation(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=1000, idempotency_key="attempt:reversed-document", **IDENTITIES,
    )
    payment = MolliePayment(
        payment_id="tr_REVERSED", status="paid", amount_cents=row.gross_minor,
        currency="EUR", checkout_url=None,
        metadata={"simorgh_purchase_id": row.id, "billing_account_id": account},
    )
    purchases.apply_verified_payment(db, payment=payment)
    purchases.apply_verified_payment(db, payment=MolliePayment(
        payment_id=payment.payment_id, status="paid", amount_cents=payment.amount_cents,
        currency="EUR", checkout_url=None, metadata=payment.metadata, refunded_cents=100,
    ))
    invoice = db.scalar(select(SimorghApiInvoice).where(SimorghApiInvoice.purchase_id == row.id))

    class TransactionProxy:
        def __getattr__(self, name):
            return getattr(db, name)

        def close(self):
            pass

    app = _app()
    app.dependency_overrides[get_current_user] = lambda: {"user_id": payer.id, "tenant_id": account}
    monkeypatch.setattr(payment_routes, "SessionLocal", TransactionProxy)
    monkeypatch.setattr(payment_routes, "_retail_account", lambda _db, _user: account)
    path = f"/v1/usage/simorgh/invoices/{invoice.id}/download"
    with TestClient(app) as client:
        listing = client.get("/v1/usage/simorgh/invoices")
        assert listing.status_code == 200
        assert listing.json()["invoices"][0]["payment_state"] == "reconciliation_required"
        document = client.get(path)
        assert document.status_code == 200
        assert "Payment reversal recorded" in document.text
        assert "Total paid:" not in document.text
        monkeypatch.setattr(payment_routes, "_retail_account", lambda _db, _user: "foreign")
        assert client.get(path).status_code == 404
        assert client.get("/v1/usage/simorgh/invoices").json()["invoices"] == []
    db.rollback()


def test_unfunded_invoice_row_cannot_be_listed(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=1000, idempotency_key="attempt:unfunded-document", **IDENTITIES,
    )
    forged = SimorghApiInvoice(
        id="sai_" + "f" * 32, purchase_id=row.id, billing_account_id=account,
        number=1, snapshot={"number": "SIM-0000001"}, issued_at=row.created_at,
    )
    db.add(forged)
    db.flush()
    with pytest.raises(purchases.PurchaseRefused, match="verified funding"):
        payment_routes._verified_invoice_documents(db, [forged])
    class TransactionProxy:
        def __getattr__(self, name):
            return getattr(db, name)

        def close(self):
            pass

    app = _app()
    app.dependency_overrides[get_current_user] = lambda: {"user_id": payer.id, "tenant_id": account}
    monkeypatch.setattr(payment_routes, "SessionLocal", TransactionProxy)
    monkeypatch.setattr(payment_routes, "_retail_account", lambda _db, _user: account)
    with TestClient(app) as client:
        assert client.get("/v1/usage/simorgh/invoices").status_code == 503
        assert client.get(f"/v1/usage/simorgh/invoices/{forged.id}/download").status_code == 503
    db.rollback()
