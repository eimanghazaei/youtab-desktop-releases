"""Resolve retail rates by the account's entitlement, never package latest."""

from datetime import UTC, datetime, timedelta

import pytest
from app.commerce.builder import PackageConfig, build_commercial_offering
from app.commerce.catalogue import CommerceRefused, retail_for_entitlement
from app.commerce.contracts import SimorghUsageTariff, offering_digest
from app.db.commerce_models import CommercialPackage, CommercialPackageVersion
from sqlalchemy import create_engine
from sqlalchemy.orm import Session


@pytest.fixture
def database():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    CommercialPackage.__table__.create(engine)
    CommercialPackageVersion.__table__.create(engine)
    with Session(engine) as session:
        session.add(
            CommercialPackage(
                id="pkg-pro",
                product_id="youtab",
                package_key="pro",
                status="active",
                seat_based="false",
                provenance_ref="test",
                created_at=datetime.now(UTC),
            )
        )
        session.commit()
        yield session
    engine.dispose()


def _add(database, *, entitlement, version, rate=9_000_000, retired=False, tariff=True):
    config = PackageConfig(
        package_key="pro",
        public_name="Pro",
        display_name="Pro",
        description="Pro",
        base_price_eur_cents=2000,
        price_per_1m_tokens_eur_cents=300,
        simorgh_usage_tariff=SimorghUsageTariff(
            currency="EUR",
            units_per_major=1_000_000,
            verified_code_task_units=60_000,
            input_per_million_units=3_000_000,
            output_per_million_units=rate,
        )
        if tariff
        else None,
    )
    document = build_commercial_offering(
        config, entitlement_version_id=entitlement, price_version=f"pro-v{version}"
    )
    now = datetime.now(UTC)
    row = CommercialPackageVersion(
        id=f"cpv-{version}",
        product_id="youtab",
        package_key="pro",
        version=version,
        price_version=f"pro-v{version}",
        entitlement_version_id=entitlement,
        effective_from=now - timedelta(days=version + 1),
        effective_until=now - timedelta(days=1) if retired else None,
        status="retired" if retired else "enabled",
        config=document.model_dump(mode="json"),
        config_digest=offering_digest(document),
        published_by="owner",
        publish_reason="test",
        provenance_ref="test",
        created_at=now,
    )
    database.add(row)
    database.commit()
    return row


def test_retired_price_stays_bound_to_old_account_entitlement(database):
    _add(database, entitlement="ent-old", version=1, retired=True)
    _add(database, entitlement="ent-new", version=2, rate=10_000_000)
    old = retail_for_entitlement(database, product_id="youtab", entitlement_version_id="ent-old")
    assert old.version_id == "cpv-1"
    assert old.document.simorgh_usage_tariff.output_per_million_units == 9_000_000
    with pytest.raises(CommerceRefused, match="one retail price"):
        retail_for_entitlement(database, product_id="foreign", entitlement_version_id="ent-old")


def test_missing_ambiguous_and_unpriced_entitlements_refuse(database):
    with pytest.raises(CommerceRefused, match="one retail price"):
        retail_for_entitlement(database, product_id="youtab", entitlement_version_id="missing")
    _add(database, entitlement="ent-old", version=1, retired=True)
    _add(database, entitlement="ent-old", version=2)
    with pytest.raises(CommerceRefused, match="one retail price"):
        retail_for_entitlement(database, product_id="youtab", entitlement_version_id="ent-old")
    _add(database, entitlement="ent-unpriced", version=3, retired=True, tariff=False)
    with pytest.raises(CommerceRefused, match="no Simorgh retail tariff"):
        retail_for_entitlement(database, product_id="youtab", entitlement_version_id="ent-unpriced")


def test_digest_and_row_entitlement_mismatch_refuse(database):
    row = _add(database, entitlement="ent-old", version=1)
    row.config = {**row.config, "description": {"default_en": "tampered"}}
    database.commit()
    with pytest.raises(CommerceRefused, match="digest"):
        retail_for_entitlement(database, product_id="youtab", entitlement_version_id="ent-old")

    database.delete(row)
    database.commit()
    row = _add(database, entitlement="ent-old", version=1)
    row.entitlement_version_id = "ent-other"
    database.commit()
    with pytest.raises(CommerceRefused, match="different price or entitlement versions"):
        retail_for_entitlement(database, product_id="youtab", entitlement_version_id="ent-other")
