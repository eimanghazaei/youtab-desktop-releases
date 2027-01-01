"""DB-backed tests for the Superadmin package-publish service (SQLite)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from app.commerce import admin_service, catalogue
from app.commerce.builder import PackageConfig
from app.commerce.contracts import SimorghUsageTariff
from app.db.commerce_models import CommercialPackage
from app.db.database import Base
from app.db.entitlement_models import PackageEntitlementVersion
from app.db.model_registry import register_all_models
from app.db.usage_ledger_models import PricingPolicyVersion
from app.usage.binding import authority_for_version
from app.usage.contracts import CODE_FIRST_ROUTE_ID, Workload
from app.usage.pricing import PRICING_POLICY_V1, PRICING_POLICY_V1_DIGEST, PRICING_POLICY_V1_VERSION
from sqlalchemy import create_engine, select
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

    # Publish the canonical pricing policy, as migration 0048 does — the
    # entitlement's ``_bind`` resolves the policy by the version it declares.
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


def _pro_config(**overrides) -> PackageConfig:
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
    return PackageConfig(**defaults)


def test_publish_package_creates_inventory_entitlement_and_commercial(db):
    result = admin_service.publish_package(
        db, config=_pro_config(), product_id=PRODUCT_ID, actor_user_id="owner-1", reason="launch"
    )
    db.commit()

    # Inventory row exists and is active.
    inv = db.execute(
        select(CommercialPackage).where(CommercialPackage.package_key == "pro")
    ).scalar_one()
    assert inv.status == "active"
    assert inv.seat_based == "false"

    # Entitlement version published with the derived 75% ceiling (split 7.5M each).
    ents = (
        db.execute(
            select(PackageEntitlementVersion).where(PackageEntitlementVersion.package_key == "pro")
        )
        .scalars()
        .all()
    )
    assert len(ents) == 1
    assert result.entitlement_version_id == ents[0].id
    assert ents[0].config["pricing_policy_version"] == PRICING_POLICY_V1_VERSION
    assert (
        ents[0].config["provider_cost"]["compute_unit_micro_usd"]
        == PRICING_POLICY_V1.compute_unit_micro_usd
    )

    # Commercial version is in force and sells at the payable price.
    live = catalogue.published(db, product_id=PRODUCT_ID, package_key="pro")
    assert live is not None
    assert live.version == 1
    assert result.version_id == live.version_id
    assert live.package_key == "pro"


def test_owner_publish_versions_code_first_profile_with_retail_price(db):
    tariff = SimorghUsageTariff(
        currency="EUR", units_per_major=1_000_000,
        verified_code_task_units=60_000, input_per_million_units=3_000_000,
        output_per_million_units=9_000_000,
    )
    result = admin_service.publish_package(
        db, config=_pro_config(simorgh_usage_tariff=tariff, simorgh_code_first_enabled=True),
        product_id=PRODUCT_ID, actor_user_id="owner-1", reason="approve code profile",
    )
    db.commit()
    authority = authority_for_version(
        db, entitlement_version_id=result.entitlement_version_id, product_id=PRODUCT_ID,
    )
    assert authority.entitlements.allows_profile(CODE_FIRST_ROUTE_ID, Workload.CHAT)
    assert not authority.entitlements.allows_profile(CODE_FIRST_ROUTE_ID, Workload.AGENT)
    retail = catalogue.retail_for_entitlement(
        db, product_id=PRODUCT_ID, entitlement_version_id=result.entitlement_version_id,
    )
    assert retail.document.simorgh_usage_tariff.verified_code_task_units == 60_000


def test_owner_can_enable_code_first_without_changing_customer_price(db):
    tariff = SimorghUsageTariff(
        currency="EUR", units_per_major=1_000_000,
        verified_code_task_units=60_000, input_per_million_units=3_000_000,
        output_per_million_units=9_000_000,
    )
    first_at = datetime.now(UTC)
    first = admin_service.publish_package(
        db, config=_pro_config(simorgh_usage_tariff=tariff),
        product_id=PRODUCT_ID, actor_user_id="owner-1", reason="initial price",
        now=first_at,
    )
    second = admin_service.publish_package(
        db, config=_pro_config(simorgh_usage_tariff=tariff, simorgh_code_first_enabled=True),
        product_id=PRODUCT_ID, actor_user_id="owner-1", reason="enable code tasks",
        now=first_at + timedelta(seconds=1),
    )
    assert second.version_id != first.version_id
    assert not authority_for_version(
        db, entitlement_version_id=first.entitlement_version_id, product_id=PRODUCT_ID,
    ).entitlements.allows_profile(CODE_FIRST_ROUTE_ID, Workload.CHAT)
    assert authority_for_version(
        db, entitlement_version_id=second.entitlement_version_id, product_id=PRODUCT_ID,
    ).entitlements.allows_profile(CODE_FIRST_ROUTE_ID, Workload.CHAT)


def test_publish_package_is_idempotent_on_inventory(db):
    admin_service.publish_package(
        db, config=_pro_config(), product_id=PRODUCT_ID, actor_user_id="owner-1", reason="first"
    )
    db.commit()
    # A second publish (new price) must NOT create a second inventory row.
    admin_service.publish_package(
        db,
        config=_pro_config(base_price_eur_cents=2500, original_price_eur_cents=None),
        product_id=PRODUCT_ID,
        actor_user_id="owner-1",
        reason="raise",
    )
    db.commit()

    rows = (
        db.execute(select(CommercialPackage).where(CommercialPackage.package_key == "pro"))
        .scalars()
        .all()
    )
    assert len(rows) == 1

    # The second publish supersedes the first commercial version.
    versions = catalogue.history(db, product_id=PRODUCT_ID, package_key="pro")
    assert len(versions) == 2
    assert versions[0].version == 2  # newest first


def test_publish_package_refuses_was_price_not_above_current(db):
    with pytest.raises(ValueError):
        admin_service.publish_package(
            db,
            config=_pro_config(original_price_eur_cents=2000),  # == base
            product_id=PRODUCT_ID,
            actor_user_id="owner-1",
            reason="bad",
        )
    # Nothing was committed: no inventory row for a failed publish.
    db.rollback()
    assert (
        db.execute(
            select(CommercialPackage).where(CommercialPackage.package_key == "pro")
        ).scalar_one_or_none()
        is None
    )


def test_publish_package_refuses_unchanged_offering(db):
    admin_service.publish_package(
        db, config=_pro_config(), product_id=PRODUCT_ID, actor_user_id="owner-1", reason="first"
    )
    db.commit()
    with pytest.raises(catalogue.CommerceRefused):
        admin_service.publish_package(
            db,
            config=_pro_config(),  # identical config
            product_id=PRODUCT_ID,
            actor_user_id="owner-1",
            reason="dup",
        )
