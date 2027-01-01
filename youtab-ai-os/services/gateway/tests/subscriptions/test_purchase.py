"""Tests for the subscription purchase + renewal service (SQLite, Mollie mocked)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from app.agent_call_wallet import mollie_client
from app.commerce import admin_service, catalogue
from app.commerce.builder import PackageConfig
from app.commerce.contracts import BillingInterval, Channel
from app.db.database import Base
from app.db.kill_switch_models import KILL_SWITCH_ROW_ID, PlatformKillSwitch
from app.db.model_registry import register_all_models
from app.db.subscription_models import Subscription
from app.db.usage_ledger_models import PricingPolicyVersion
from app.security import payment_effect_gate
from app.security.effect_kill_switch import EffectKillSwitchRefused
from app.subscriptions import routes, service
from app.subscriptions.schemas import CheckoutRequest
from app.usage.pricing import PRICING_POLICY_V1, PRICING_POLICY_V1_DIGEST, PRICING_POLICY_V1_VERSION
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

PRODUCT_ID = "youtab"


@pytest.fixture()
def db():
    register_all_models()
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    maker = sessionmaker(bind=engine)
    session = maker()
    now = datetime.now(UTC)
    session.add(
        PricingPolicyVersion(
            id="ppv_test_v1",
            policy_version=PRICING_POLICY_V1_VERSION,
            product_id=PRODUCT_ID,
            effective_from=now,
            effective_until=None,
            status="enabled",
            config=PRICING_POLICY_V1.model_dump(mode="json"),
            config_digest=PRICING_POLICY_V1_DIGEST,
            provenance_ref="owner/test",
            created_at=now,
        )
    )
    session.add(PlatformKillSwitch(id=KILL_SWITCH_ROW_ID, armed=False, version=1))
    session.commit()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _set_switch(db, *, armed: bool | None) -> None:
    row = db.get(PlatformKillSwitch, KILL_SWITCH_ROW_ID)
    if armed is None:
        if row is not None:
            db.delete(row)
    else:
        assert row is not None
        row.armed = armed
        row.version += 1
        if armed:
            row.armed_at = datetime.now(UTC)
            row.armed_by = "owner-test"
    db.commit()


def _publish_pro(db) -> None:
    admin_service.publish_package(
        db,
        config=PackageConfig(
            package_key="pro",
            public_name="Pro",
            display_name="Pro",
            description="Chat and agent.",
            base_price_eur_cents=2000,
            original_price_eur_cents=2500,
            price_per_1m_tokens_eur_cents=200,
        ),
        product_id=PRODUCT_ID,
        actor_user_id="owner",
        reason="launch",
    )
    db.commit()


def _quote(db) -> catalogue.PurchaseQuote:
    return catalogue.quote_purchase(
        db,
        product_id=PRODUCT_ID,
        package_key="pro",
        billing_interval=BillingInterval.MONTHLY,
        currency="EUR",
        channel=Channel.WEB,
    )


def _fake_payment(
    status="open",
    metadata=None,
    payment_id="tr_test123",
    checkout_url="https://pay.example",
    amount_cents=2000,
    customer_id=None,
    mandate_id=None,
):
    return mollie_client.MolliePayment(
        payment_id=payment_id,
        status=status,
        amount_cents=amount_cents,
        currency="EUR",
        checkout_url=checkout_url,
        metadata=metadata or {},
        customer_id=customer_id,
        mandate_id=mandate_id,
    )


def _paid_meta(sub, **overrides) -> dict:
    meta = {
        "type": "subscription",
        "subscription_id": sub.id,
        "package_key": "pro",
        "product_id": "youtab",
        "org_id": "org_1",
        "billing_interval": "monthly",
        "amount_cents": 2000,
        "currency": "EUR",
        "renewal": False,
    }
    meta.update(overrides)
    return meta


async def _start(db, quote_digest, org_id="org_1"):
    return await service.start_checkout(
        db,
        product_id=PRODUCT_ID,
        package_key="pro",
        quote_digest=quote_digest,
        billing_interval=BillingInterval.MONTHLY,
        currency="EUR",
        channel=Channel.WEB,
        org_id=org_id,
        user_id="user_1",
        customer_name="Test User",
        redirect_url="https://youtab.io/web-os/",
        webhook_url="https://youtab.io/v1/subscriptions/webhook/mollie",
    )


def _checkout(db, q, customer_id="cst_1"):
    """Run a checkout with the Mollie customer + payment calls mocked."""
    with (
        patch.object(mollie_client, "create_customer", new=AsyncMock(return_value=customer_id)),
        patch.object(
            mollie_client, "create_payment", new=AsyncMock(return_value=_fake_payment())
        ) as pay,
    ):
        sub, payment = asyncio.run(_start(db, q.quote_digest))
    return sub, payment, pay


def _grant(db, sub, *, customer_id: str | None = "cst_1", mandate_id: str | None = "mdt_1"):
    paid = _fake_payment(
        status="paid",
        metadata=_paid_meta(sub),
        customer_id=customer_id,
        mandate_id=mandate_id,
    )
    with patch.object(mollie_client, "get_payment", new=AsyncMock(return_value=paid)):
        return asyncio.run(service.handle_webhook(db, payment_id="tr_test123"))


def _make_due(db, sub):
    db.expire_all()
    row = db.get(Subscription, sub.id)
    row.current_period_end = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=1)
    db.commit()


def test_start_checkout_creates_customer_and_unverified_subscription(db):
    _publish_pro(db)
    q = _quote(db)
    sub, payment, pay = _checkout(db, q)
    assert payment.checkout_url == "https://pay.example"
    assert sub.package_key == "pro"
    assert sub.payment_verified_at is None
    assert sub.mollie_customer_id == "cst_1"
    sent = pay.await_args.kwargs
    assert sent["sequence_type"] == "first"
    assert sent["customer_id"] == "cst_1"
    assert sent["metadata"]["renewal"] is False


def test_start_checkout_refuses_stale_quote(db):
    _publish_pro(db)
    with (
        patch.object(mollie_client, "create_customer", new=AsyncMock(return_value="cst_1")),
        patch.object(mollie_client, "create_payment", new=AsyncMock(return_value=_fake_payment())),
        pytest.raises(service.CheckoutRefused) as exc,
    ):
        asyncio.run(_start(db, "0" * 64))
    assert exc.value.code == "quote_stale"


@pytest.mark.parametrize("switch_state", [True, None], ids=["armed", "missing"])
def test_checkout_authority_preflight_creates_no_row_and_calls_no_provider(db, switch_state):
    _publish_pro(db)
    q = _quote(db)
    _set_switch(db, armed=switch_state)
    customer = AsyncMock()
    payment = AsyncMock()

    with (
        patch.object(mollie_client, "create_customer", new=customer),
        patch.object(mollie_client, "create_payment", new=payment),
        pytest.raises(EffectKillSwitchRefused),
    ):
        asyncio.run(_start(db, q.quote_digest))

    customer.assert_not_awaited()
    payment.assert_not_awaited()
    db.expire_all()
    assert db.query(Subscription).all() == []


def test_checkout_authority_query_error_creates_no_row_and_calls_no_provider(db, monkeypatch):
    _publish_pro(db)
    q = _quote(db)

    def fail_query(_db, **_kwargs):
        raise RuntimeError("authority database unavailable")

    monkeypatch.setattr(payment_effect_gate, "require_effect_execution_enabled", fail_query)
    customer = AsyncMock()
    payment = AsyncMock()
    with (
        patch.object(mollie_client, "create_customer", new=customer),
        patch.object(mollie_client, "create_payment", new=payment),
        pytest.raises(EffectKillSwitchRefused, match="kill_switch_state_unavailable"),
    ):
        asyncio.run(_start(db, q.quote_digest))

    customer.assert_not_awaited()
    payment.assert_not_awaited()
    db.expire_all()
    assert db.query(Subscription).all() == []


def test_checkout_rechecks_authority_before_first_payment(db, monkeypatch):
    _publish_pro(db)
    q = _quote(db)
    checks = 0

    class SequencedPermit:
        def __init__(self, permit_db):
            self.db = permit_db

        def __enter__(self):
            nonlocal checks
            checks += 1
            if checks == 3:
                raise EffectKillSwitchRefused("kill_switch_active")
            return

        def __exit__(self, exc_type, *_args):
            if exc_type is None:
                self.db.commit()
            else:
                self.db.rollback()
            return False

    monkeypatch.setattr(service, "payment_effect_permit", SequencedPermit)
    customer = AsyncMock(return_value="cst_1")
    payment = AsyncMock()
    with (
        patch.object(mollie_client, "create_customer", new=customer),
        patch.object(mollie_client, "create_payment", new=payment),
        pytest.raises(EffectKillSwitchRefused),
    ):
        asyncio.run(_start(db, q.quote_digest))

    customer.assert_awaited_once()
    payment.assert_not_awaited()
    db.expire_all()
    row = db.query(Subscription).one()
    assert row.mollie_customer_id == "cst_1"
    assert row.payment_verified_at is None


def test_checkout_route_maps_effect_refusal_to_honest_503(monkeypatch):
    request = CheckoutRequest(package_key="pro", quote_digest="0" * 64)
    monkeypatch.setattr(mollie_client, "is_configured", lambda: True)
    monkeypatch.setattr(routes, "_public_base_url", lambda: "https://api.youtab.io")
    monkeypatch.setattr(
        routes, "SessionLocal", lambda: type("DB", (), {"close": lambda self: None})()
    )

    async def refuse(*_args, **_kwargs):
        raise EffectKillSwitchRefused("kill_switch_active")

    monkeypatch.setattr(service, "start_checkout", refuse)
    with pytest.raises(HTTPException) as raised:
        asyncio.run(
            routes.checkout(
                request,
                user={"tenant_id": "org_1", "user_id": "user_1", "username": "User"},
            )
        )

    assert raised.value.status_code == 503
    assert raised.value.detail["code"] == "payment_effect_disabled"


def test_webhook_grants_and_stores_mandate(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    assert _grant(db, sub) == "granted"
    db.expire_all()
    row = db.get(Subscription, sub.id)
    assert row.payment_verified_at is not None
    assert row.mollie_customer_id == "cst_1"
    assert row.mollie_mandate_id == "mdt_1"
    assert row.current_period_end is not None


def test_webhook_is_idempotent(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    assert _grant(db, sub) == "granted"
    assert _grant(db, sub) == "already_verified"


def test_webhook_supersedes_prior_subscription(db):
    _publish_pro(db)
    q = _quote(db)
    first, _, _ = _checkout(db, q)
    second, _, _ = _checkout(db, q)
    assert _grant(db, second) == "granted"
    db.expire_all()
    assert db.get(Subscription, first.id).active is False
    assert db.get(Subscription, second.id).active is True


def test_webhook_refuses_org_mismatch(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    paid = _fake_payment(status="paid", metadata=_paid_meta(sub, org_id="other"))
    with patch.object(mollie_client, "get_payment", new=AsyncMock(return_value=paid)):
        assert (
            asyncio.run(service.handle_webhook(db, payment_id="tr_test123")) == "binding_mismatch"
        )


def test_webhook_refuses_amount_mismatch(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    paid = _fake_payment(status="paid", amount_cents=1999, metadata=_paid_meta(sub))
    with patch.object(mollie_client, "get_payment", new=AsyncMock(return_value=paid)):
        assert asyncio.run(service.handle_webhook(db, payment_id="tr_test123")) == "amount_mismatch"


def test_webhook_ignores_unpaid_payment(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    declined = _fake_payment(status="canceled", metadata=_paid_meta(sub))
    with patch.object(mollie_client, "get_payment", new=AsyncMock(return_value=declined)):
        assert asyncio.run(service.handle_webhook(db, payment_id="tr_test123")) == "not_paid"


def test_cancel_sets_flag_without_refund(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    _grant(db, sub)
    db.expire_all()
    row = service.cancel_subscription(db, org_id="org_1", product_id=PRODUCT_ID)
    assert row is not None
    assert row.cancel_at_period_end is True
    assert row.active is True  # still grants until period end
    assert row.payment_verified_at is not None  # no refund path


def test_cancel_returns_none_without_subscription(db):
    assert service.cancel_subscription(db, org_id="nobody", product_id=PRODUCT_ID) is None


def test_renewal_extends_period_and_clears_claim(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    _grant(db, sub)
    db.expire_all()
    row = db.get(Subscription, sub.id)
    before = row.current_period_end
    row.renewal_payment_id = "tr_renewal"  # the claim recorded before the payment
    db.commit()

    renewal = _fake_payment(
        status="paid", payment_id="tr_renewal", metadata=_paid_meta(sub, renewal=True)
    )
    with patch.object(mollie_client, "get_payment", new=AsyncMock(return_value=renewal)):
        assert asyncio.run(service.handle_webhook(db, payment_id="tr_renewal")) == "renewed"
    db.expire_all()
    row = db.get(Subscription, sub.id)
    assert row.current_period_end == before + timedelta(days=30)
    assert row.renewal_claimed_at is None
    assert row.renewal_payment_id is None


def test_renewal_failure_releases_claim(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    _grant(db, sub)
    db.expire_all()
    row = db.get(Subscription, sub.id)
    row.renewal_claimed_at = datetime.now(UTC)
    row.renewal_payment_id = "tr_renewal"
    db.commit()

    failed = _fake_payment(
        status="failed", payment_id="tr_renewal", metadata=_paid_meta(sub, renewal=True)
    )
    with patch.object(mollie_client, "get_payment", new=AsyncMock(return_value=failed)):
        assert asyncio.run(service.handle_webhook(db, payment_id="tr_renewal")) == "renewal_failed"
    db.expire_all()
    assert db.get(Subscription, sub.id).renewal_claimed_at is None


def test_renewal_webhook_recovers_provider_id_from_durable_attempt(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    _grant(db, sub)
    db.expire_all()
    row = db.get(Subscription, sub.id)
    before = row.current_period_end
    attempt_id = "renewal_0123456789abcdef0123456789abcdef"
    row.renewal_claimed_at = datetime.now(UTC)
    row.renewal_payment_id = attempt_id
    db.commit()

    renewal = _fake_payment(
        status="paid",
        payment_id="tr_recovered",
        metadata=_paid_meta(sub, renewal=True, renewal_attempt_id=attempt_id),
    )
    with patch.object(mollie_client, "get_payment", new=AsyncMock(return_value=renewal)):
        assert asyncio.run(service.handle_webhook(db, payment_id="tr_recovered")) == "renewed"

    db.expire_all()
    row = db.get(Subscription, sub.id)
    assert row.current_period_end == before + timedelta(days=30)
    assert row.renewal_claimed_at is None
    assert row.renewal_payment_id is None


def test_run_renewals_charges_due_subscription(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    _grant(db, sub)
    _make_due(db, sub)

    with patch.object(
        mollie_client, "create_payment", new=AsyncMock(return_value=_fake_payment())
    ) as pay:
        started = asyncio.run(service.run_renewals(db, webhook_url="https://youtab.io/w"))
    assert started == 1
    sent = pay.await_args.kwargs
    assert sent["sequence_type"] == "recurring"
    assert sent["customer_id"] == "cst_1"
    assert sent["mandate_id"] == "mdt_1"
    assert sent["metadata"]["renewal"] is True
    assert sent["metadata"]["renewal_attempt_id"] == sent["idempotency_key"]
    db.expire_all()
    assert db.get(Subscription, sub.id).renewal_claimed_at is not None


@pytest.mark.parametrize("failure_mode", ["armed", "missing", "query_error"])
def test_renewal_authority_preflight_creates_no_claim_and_calls_no_provider(
    db, monkeypatch, failure_mode
):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    _grant(db, sub)
    _make_due(db, sub)

    if failure_mode == "armed":
        _set_switch(db, armed=True)
    elif failure_mode == "missing":
        _set_switch(db, armed=None)
    else:

        def fail_query(_db, **_kwargs):
            raise RuntimeError("authority database unavailable")

        monkeypatch.setattr(payment_effect_gate, "require_effect_execution_enabled", fail_query)

    payment = AsyncMock()
    with patch.object(mollie_client, "create_payment", new=payment):
        started = asyncio.run(service.run_renewals(db, webhook_url="https://youtab.io/w"))

    assert started == 0
    payment.assert_not_awaited()
    db.expire_all()
    row = db.get(Subscription, sub.id)
    assert row.renewal_claimed_at is None
    assert row.renewal_payment_id is None


def test_renewal_final_gate_race_retains_attempt_and_calls_no_provider(db, monkeypatch):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    _grant(db, sub)
    _make_due(db, sub)
    checks = 0

    class SequencedPermit:
        def __init__(self, _db):
            pass

        def __enter__(self):
            nonlocal checks
            checks += 1
            if checks == 2:
                raise EffectKillSwitchRefused("kill_switch_active")

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(service, "payment_effect_permit", SequencedPermit)
    payment = AsyncMock()
    with patch.object(mollie_client, "create_payment", new=payment):
        assert asyncio.run(service.run_renewals(db, webhook_url="https://youtab.io/w")) == 0

    payment.assert_not_awaited()
    db.expire_all()
    row = db.get(Subscription, sub.id)
    assert row.renewal_claimed_at is not None
    assert row.renewal_payment_id.startswith("renewal_")


def test_run_renewals_does_not_double_charge(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    _grant(db, sub)
    _make_due(db, sub)

    with patch.object(mollie_client, "create_payment", new=AsyncMock(return_value=_fake_payment())):
        assert asyncio.run(service.run_renewals(db, webhook_url="https://youtab.io/w")) == 1
    # The claim is still fresh -> a second run charges nothing.
    with patch.object(mollie_client, "create_payment", new=AsyncMock()) as pay:
        assert asyncio.run(service.run_renewals(db, webhook_url="https://youtab.io/w")) == 0
    pay.assert_not_awaited()


def test_run_renewals_skips_cancelled(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    _grant(db, sub)
    db.expire_all()
    row = db.get(Subscription, sub.id)
    row.current_period_end = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=1)
    row.cancel_at_period_end = True
    db.commit()

    with patch.object(mollie_client, "create_payment", new=AsyncMock()) as pay:
        assert asyncio.run(service.run_renewals(db, webhook_url="https://youtab.io/w")) == 0
    pay.assert_not_awaited()


def test_run_renewals_skips_without_mandate(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    _grant(db, sub, customer_id=None, mandate_id=None)
    _make_due(db, sub)

    with patch.object(mollie_client, "create_payment", new=AsyncMock()) as pay:
        assert asyncio.run(service.run_renewals(db, webhook_url="https://youtab.io/w")) == 0
    pay.assert_not_awaited()


def test_webhook_rejects_stale_renewal_payment(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    _grant(db, sub)
    db.expire_all()
    row = db.get(Subscription, sub.id)
    row.renewal_payment_id = "tr_current"  # a newer renewal is in flight
    db.commit()

    # A delayed terminal webhook for an OLDER payment must not clear the newer claim.
    old = _fake_payment(
        status="failed", payment_id="tr_old", metadata=_paid_meta(sub, renewal=True)
    )
    with patch.object(mollie_client, "get_payment", new=AsyncMock(return_value=old)):
        assert asyncio.run(service.handle_webhook(db, payment_id="tr_old")) == "stale_webhook"
    db.expire_all()
    row = db.get(Subscription, sub.id)
    assert row.renewal_payment_id == "tr_current"  # untouched


def test_run_renewals_recovers_lost_webhook_without_double_charge(db):
    _publish_pro(db)
    q = _quote(db)
    sub, _, _ = _checkout(db, q)
    _grant(db, sub)
    _make_due(db, sub)

    # First run: claims + starts a renewal payment.
    with patch.object(
        mollie_client,
        "create_payment",
        new=AsyncMock(return_value=_fake_payment(payment_id="tr_renewal")),
    ):
        assert asyncio.run(service.run_renewals(db, webhook_url="https://youtab.io/w")) == 1
    db.expire_all()
    row = db.get(Subscription, sub.id)
    assert row.renewal_payment_id == "tr_renewal"

    # The webhook is lost; the claim ages out. The retry must reconcile the
    # paid payment and NOT charge again.
    row.renewal_claimed_at = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=25)
    db.commit()

    paid = _fake_payment(
        status="paid", payment_id="tr_renewal", metadata=_paid_meta(sub, renewal=True)
    )
    with (
        patch.object(mollie_client, "get_payment", new=AsyncMock(return_value=paid)),
        patch.object(mollie_client, "create_payment", new=AsyncMock()) as pay,
    ):
        started = asyncio.run(service.run_renewals(db, webhook_url="https://youtab.io/w"))
    assert started == 0  # recovered, not re-charged
    pay.assert_not_awaited()
    db.expire_all()
    row = db.get(Subscription, sub.id)
    assert row.renewal_claimed_at is None
    assert row.renewal_payment_id is None
    assert row.current_period_end > datetime.now(UTC).replace(tzinfo=None)
