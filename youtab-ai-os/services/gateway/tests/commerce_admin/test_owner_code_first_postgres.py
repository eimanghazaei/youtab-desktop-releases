"""Owner-published Code-First profile and retail hold on a real PostgreSQL ledger."""

from __future__ import annotations

import os
import uuid
from datetime import timedelta

import pytest
from app.commerce import admin_service, catalogue
from app.commerce.contracts import SimorghUsageTariff
from app.commerce.schemas import PackagePublishRequest
from app.db.entitlement_models import PackageEntitlementVersion
from app.db.usage_ledger_models import UsageCreditFunding, UsageReservation
from app.usage.binding import authority_for_version
from app.usage.contracts import (
    CODE_FIRST_ROUTE_ID,
    ProviderUsage,
    UsageRefusalCode,
    UsageRefused,
    Workload,
)
from app.usage.reservation import reserve
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session


@pytest.mark.skipif(
    not os.getenv("USAGE_TEST_DATABASE_URL", "").startswith("postgresql"),
    reason="an isolated PostgreSQL test database is required",
)
def test_owner_publication_reaches_account_bound_code_hold():
    engine = create_engine(os.environ["USAGE_TEST_DATABASE_URL"])
    suffix = uuid.uuid4().hex[:12]
    package_key = f"code_{suffix}"
    account = f"acct_{suffix}"
    foreign_account = f"foreign_{suffix}"
    tariff = SimorghUsageTariff(
        currency="EUR", units_per_major=1_000_000,
        verified_code_task_units=60_000, input_per_million_units=3_000_000,
        output_per_million_units=9_000_000,
    )

    def config(*, enabled: bool):
        return PackagePublishRequest(
            package_key=package_key, public_name="Code profile test",
            display_name="Code profile test", description="Isolated publication check",
            reason="Owner-requested capability change",
            base_price_eur_cents=2000, price_per_1m_tokens_eur_cents=200,
            simorgh_usage_tariff=tariff, simorgh_code_first_enabled=enabled,
        ).to_config()

    try:
        with Session(engine) as db:
            # One transaction is rolled back in full. Two distinct effective
            # instants precede its fixed PostgreSQL transaction clock.
            database_now = db.scalar(text("SELECT now()"))
            first = admin_service.publish_package(
                db, config=config(enabled=False), product_id=admin_service.PRODUCT_ID,
                actor_user_id="owner-pg-test", reason="initial offer",
                now=database_now - timedelta(seconds=2),
            )
            second = admin_service.publish_package(
                db, config=config(enabled=True), product_id=admin_service.PRODUCT_ID,
                actor_user_id="owner-pg-test", reason="enable code profile",
                now=database_now - timedelta(seconds=1),
            )
            old = db.get(PackageEntitlementVersion, first.entitlement_version_id)
            new = db.get(PackageEntitlementVersion, second.entitlement_version_id)
            assert old.config_digest != new.config_digest
            assert not authority_for_version(
                db, entitlement_version_id=old.id, product_id=admin_service.PRODUCT_ID,
            ).entitlements.allows_profile(CODE_FIRST_ROUTE_ID, Workload.CHAT)
            authority = authority_for_version(
                db, entitlement_version_id=new.id, product_id=admin_service.PRODUCT_ID,
            )
            assert authority.entitlements.allows_profile(CODE_FIRST_ROUTE_ID, Workload.CHAT)
            assert not authority.entitlements.allows_profile(CODE_FIRST_ROUTE_ID, Workload.AGENT)
            retail = catalogue.retail_for_entitlement(
                db, product_id=admin_service.PRODUCT_ID, entitlement_version_id=new.id,
            )
            assert retail.version_id == second.version_id
            assert retail.document.simorgh_usage_tariff == tariff

            def request(billing_account_id: str, *, profile_id: str = CODE_FIRST_ROUTE_ID):
                return {
                    "billing_account_id": billing_account_id,
                    "tenant_id": billing_account_id,
                    "product_id": admin_service.PRODUCT_ID,
                    "principal_user_id": "pilot-user",
                    "profile_id": profile_id,
                    "operation": "chat",
                    "estimated_usage": ProviderUsage(),
                    "engine_id": CODE_FIRST_ROUTE_ID,
                    "idempotency_key": f"idem-{uuid.uuid4().hex}",
                    "correlation_id": f"run-{uuid.uuid4().hex}",
                    "authority": authority,
                    "retail_required": True,
                    "retail_code_only": True,
                }

            with pytest.raises(UsageRefused) as unfunded:
                reserve(db, **request(account))
            assert unfunded.value.code is UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT
            db.add(UsageCreditFunding(
                id=f"fund-{suffix}", billing_account_id=account,
                product_id=admin_service.PRODUCT_ID, currency="EUR",
                units_per_major=1_000_000, amount_units=60_000,
                source_kind="owner_grant", source_ref=f"owner-{suffix}",
                authorized_by="owner-pg-test", created_at=database_now,
            ))
            db.flush()

            with pytest.raises(UsageRefused) as foreign:
                reserve(db, **request(foreign_account))
            assert foreign.value.code is UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT
            with pytest.raises(UsageRefused) as wrong_profile:
                reserve(db, **request(account, profile_id="amour.v03"))
            assert wrong_profile.value.code is UsageRefusalCode.PROFILE_NOT_ENTITLED
            assert db.scalar(select(UsageReservation.id).where(
                UsageReservation.billing_account_id.in_((account, foreign_account))
            )) is None

            outcome = reserve(db, **request(account))
            row = db.get(UsageReservation, outcome.reservation_id)
            assert row.entitlement_version_id == new.id
            assert row.retail_commercial_version_id == second.version_id
            assert row.retail_reserved_units == tariff.verified_code_task_units
            assert row.reserved_micro_usd == 0
            assert old.config_digest != new.config_digest
            db.rollback()
    finally:
        engine.dispose()
