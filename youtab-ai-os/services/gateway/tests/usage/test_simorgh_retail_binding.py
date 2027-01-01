"""Retail provenance is bound to the existing PostgreSQL usage lifecycle."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from app.commerce.builder import PackageConfig, build_commercial_offering
from app.commerce.contracts import SimorghUsageTariff, offering_digest
from app.db.commerce_models import CommercialPackage, CommercialPackageVersion
from app.db.usage_ledger_models import UsageCreditFunding, UsageLedgerEvent, UsageReservation
from app.usage import reservation as lifecycle
from app.usage.contracts import UsageRefusalCode, UsageRefused

from .harness import FLASH, POSTGRES_ONLY, PRODUCT, TINY, WIDE_KEY, args, authority_of, new_account

pytestmark = POSTGRES_ONLY


def _publish(db, entitlement_id: str, *, package_key=WIDE_KEY):
    suffix = uuid.uuid4().hex[:12]
    now = datetime.now(UTC)
    db.add(
        CommercialPackage(
            id=f"pkg-{suffix}",
            product_id=PRODUCT,
            package_key=package_key,
            status="active",
            seat_based="false",
            provenance_ref="retail-test",
            created_at=now,
        )
    )
    document = build_commercial_offering(
        PackageConfig(
            package_key=package_key,
            public_name="Test",
            display_name="Test",
            description="Test",
            base_price_eur_cents=2000,
            price_per_1m_tokens_eur_cents=300,
            simorgh_usage_tariff=SimorghUsageTariff(
                currency="EUR",
                units_per_major=1_000_000,
                verified_code_task_units=60_000,
                input_per_million_units=3_000_000,
                output_per_million_units=9_000_000,
            ),
        ),
        entitlement_version_id=entitlement_id,
        price_version=f"test-{suffix}",
    )
    row = CommercialPackageVersion(
        id=f"cpv-{suffix}",
        product_id=PRODUCT,
        package_key=package_key,
        version=1,
        price_version=f"test-{suffix}",
        entitlement_version_id=entitlement_id,
        effective_from=now - timedelta(days=1),
        status="enabled",
        config=document.model_dump(mode="json"),
        config_digest=offering_digest(document),
        published_by="owner",
        publish_reason="retail-test",
        provenance_ref="retail-test",
        created_at=now,
    )
    db.add(row)
    db.flush()
    return row


def test_retail_version_is_copied_into_reservation_and_append_only_event(db):
    authority = authority_of(db)
    row = _publish(db, authority.entitlement_version_id)
    request = args(db, new_account(), authority=authority)
    db.add(UsageCreditFunding(
        id=f"fund-{uuid.uuid4().hex}", billing_account_id=request["billing_account_id"],
        product_id=PRODUCT, currency="EUR", units_per_major=1_000_000,
        amount_units=60_000, source_kind="owner_grant",
        source_ref=f"owner-{uuid.uuid4().hex}", authorized_by="owner", created_at=datetime.now(UTC),
    ))
    db.flush()
    code_request = request | {
        "estimated_usage": lifecycle.ProviderUsage(),
        "correlation_id": f"run-{uuid.uuid4().hex}",
    }
    outcome = lifecycle.reserve(db, **code_request, retail_required=True, retail_code_only=True)
    reservation = db.get(UsageReservation, outcome.reservation_id)
    event = db.scalar(
        sa.select(UsageLedgerEvent).where(UsageLedgerEvent.reservation_id == outcome.reservation_id)
    )
    assert (reservation.retail_commercial_version_id, reservation.retail_commercial_digest) == (
        row.id,
        row.config_digest,
    )
    assert (event.retail_commercial_version_id, event.retail_commercial_digest) == (
        row.id,
        row.config_digest,
    )
    assert lifecycle.reserve(db, **code_request, retail_required=True, retail_code_only=True).replayed
    with pytest.raises(UsageRefused) as unsettled:
        lifecycle.settle(
            db,
            reservation_id=outcome.reservation_id,
            billing_account_id=request["billing_account_id"],
            usage=TINY,
            engine_id=FLASH,
        )
    assert unsettled.value.code is UsageRefusalCode.GOVERNANCE_UNAVAILABLE
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent)) == 1
    lifecycle.release(
        db,
        reservation_id=outcome.reservation_id,
        billing_account_id=request["billing_account_id"],
    )
    released = db.scalar(
        sa.select(UsageLedgerEvent).where(
            UsageLedgerEvent.reservation_id == outcome.reservation_id,
            UsageLedgerEvent.event_type == "released",
        )
    )
    assert (released.retail_commercial_version_id, released.retail_commercial_digest) == (
        row.id,
        row.config_digest,
    )
    with pytest.raises(UsageRefused) as conflict:
        lifecycle.reserve(db, **request)
    assert conflict.value.code is UsageRefusalCode.IDEMPOTENCY_CONFLICT
    with pytest.raises(sa.exc.DBAPIError), db.begin_nested():
        db.execute(
            sa.update(UsageReservation)
            .where(UsageReservation.id == outcome.reservation_id)
            .values(retail_commercial_digest="0" * 64)
        )


def test_missing_retail_tariff_refuses_before_any_reservation(db):
    request = args(db, new_account()) | {"correlation_id": f"run-{uuid.uuid4().hex}"}
    with pytest.raises(UsageRefused) as refusal:
        lifecycle.reserve(db, **request, retail_required=True, retail_code_only=True)
    assert refusal.value.code is UsageRefusalCode.GOVERNANCE_UNAVAILABLE
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageReservation)) == 0
