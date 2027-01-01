"""DB-backed tests for the public storefront (SQLite)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from app.commerce import admin_service, catalogue
from app.commerce.builder import PackageConfig
from app.commerce.contracts import BillingInterval, Channel
from app.db.database import Base
from app.db.model_registry import register_all_models
from app.db.usage_ledger_models import PricingPolicyVersion
from app.usage.pricing import PRICING_POLICY_V1, PRICING_POLICY_V1_DIGEST, PRICING_POLICY_V1_VERSION
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

PRODUCT_ID = admin_service.PRODUCT_ID


@pytest.fixture()
def db():
    register_all_models()
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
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
    session.commit()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _publish_pro(db, **overrides) -> None:
    defaults = {
        "package_key": "pro",
        "public_name": "Pro",
        "display_name": "Pro",
        "description": "Chat and agent.",
        "base_price_eur_cents": 2000,
        "original_price_eur_cents": 2500,
        "usage_ceiling_bps": 7500,
        "price_per_1m_tokens_eur_cents": 200,
    }
    defaults.update(overrides)
    admin_service.publish_package(
        db,
        config=PackageConfig(**defaults),
        product_id=PRODUCT_ID,
        actor_user_id="owner",
        reason="launch",
    )
    db.commit()


def test_storefront_lists_published_package(db):
    _publish_pro(db)
    offerings = catalogue.storefront(db, product_id=PRODUCT_ID)
    assert [o.package_key for o in offerings] == ["pro"]
    o = offerings[0]
    assert o.purchasable is True
    assert len(o.quotes) == 1
    # "was" EUR 25 -> EUR 20 via the fixed-amount discount.
    assert o.quotes[0].original_price_minor == 2500
    assert o.quotes[0].final_price_minor == 2000
    assert o.quotes[0].discount_active is True


def test_storefront_omits_unpublished_package(db):
    admin_service.ensure_package_in_inventory(
        db, product_id=PRODUCT_ID, package_key="team", actor_user_id="owner"
    )
    db.commit()
    offerings = catalogue.storefront(db, product_id=PRODUCT_ID)
    assert all(o.package_key != "team" for o in offerings)


def test_storefront_hides_withdrawn_package(db):
    _publish_pro(db)
    catalogue.withdraw_from_sale(
        db, product_id=PRODUCT_ID, package_key="pro", actor_user_id="owner", reason="stop"
    )
    db.commit()
    # Still listed (published) but no longer purchasable.
    offerings = catalogue.storefront(db, product_id=PRODUCT_ID)
    assert [o.package_key for o in offerings] == ["pro"]
    assert offerings[0].purchasable is False


def test_quote_returns_derived_price_and_digest(db):
    _publish_pro(db)
    q = catalogue.quote_purchase(
        db,
        product_id=PRODUCT_ID,
        package_key="pro",
        billing_interval=BillingInterval.MONTHLY,
        currency="EUR",
        channel=Channel.WEB,
    )
    assert q.package_key == "pro"
    assert q.original_price_minor == 2500
    assert q.final_price_minor == 2000
    assert q.quote_digest  # non-empty, bound to version + amount


def test_quote_refuses_unknown_package(db):
    with pytest.raises(catalogue.CommerceRefused):
        catalogue.quote_purchase(
            db,
            product_id=PRODUCT_ID,
            package_key="nope",
            billing_interval=BillingInterval.MONTHLY,
            currency="EUR",
            channel=Channel.WEB,
        )
