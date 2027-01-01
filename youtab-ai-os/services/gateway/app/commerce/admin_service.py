"""Superadmin operations that coordinate the three domains a package publish
touches — inventory, entitlement, commercial — in one transaction.

The existing ``app.commerce.catalogue`` and ``app.entitlements.publication``
each publish exactly one immutable, digest-checked version. Neither knows how
to add a package key to the inventory, and neither should: that is the
Superadmin panel's job, and this is the single place it lives so the panel,
the storefront and the checkout never re-derive it.

OWASP mapping
-------------
* A01 Broken Access Control — no authorization here by design; the caller
  (routes) enforces ``super_admin`` + step-up. This layer only coordinates.
* A04 Insecure Design — money is integer EUR cents / basis points / micro-EUR;
  the builder refuses bad ratios and a "was" price at/below the current price.
* A08 Software/Data Integrity — every version is digest-checked by the existing
  publication modules; nothing here bypasses them.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from app.db.commerce_models import CommercialPackage
from app.db.entitlement_models import PackageEntitlementVersion
from app.db.usage_ledger_models import PricingPolicyVersion
from app.entitlements.contracts import document_digest
from app.entitlements.publication import publish_entitlement_version
from app.usage.pricing import PricingContractError, parse_pricing_document, pricing_digest
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import catalogue
from .builder import PackageConfig, build_commercial_offering, build_entitlement_document
from .catalogue import PublishedOffering

#: Entitlement + commercial versions live under this product id (see
#: ``app/commerce/canonical.py`` and migrations 0048/0049/0060).
PRODUCT_ID = "youtab"


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def ensure_package_in_inventory(
    db: Session,
    *,
    product_id: str,
    package_key: str,
    seat_based: bool = False,
    actor_user_id: str,
    now: datetime | None = None,
) -> CommercialPackage:
    """Get or create the inventory row for ``package_key``.

    Creating a key is idempotent: a key that already exists is returned
    unchanged, never edited, so "add a package I already added" cannot corrupt
    the stable vocabulary the entitlement and commercial versions reference.
    """
    now = _as_utc(now or datetime.now(UTC))
    row = db.execute(
        select(CommercialPackage)
        .where(
            CommercialPackage.product_id == product_id,
            CommercialPackage.package_key == package_key,
        )
        # Serialize concurrent publishes for the same package: the lock on the
        # inventory row makes the version allocation below mutually exclusive.
        .with_for_update()
    ).scalar_one_or_none()
    if row is not None:
        return row

    row = CommercialPackage(
        id=f"cpkg_{uuid.uuid4().hex}",
        product_id=product_id,
        package_key=package_key,
        status="active",
        legacy_plan_id=None,
        seat_based="true" if seat_based else "false",
        provenance_ref=f"superadmin/{actor_user_id}",
        created_at=now,
    )
    db.add(row)
    db.flush()
    return row


def _next_entitlement_version(db: Session, *, product_id: str, package_key: str) -> int:
    highest = db.execute(
        select(PackageEntitlementVersion.version)
        .where(
            PackageEntitlementVersion.product_id == product_id,
            PackageEntitlementVersion.package_key == package_key,
        )
        .order_by(PackageEntitlementVersion.version.desc())
        .limit(1)
    ).scalar_one_or_none()
    return int(highest or 0) + 1


def _price_signature(document) -> tuple:
    """The customer-facing price content, independent of version identifiers.

    This is compared alongside the published entitlement digest: changing what
    a package permits must remain publishable even when its price is unchanged.
    """
    offer = document.offers[0]
    discount = offer.discount
    return (
        offer.billing_interval,
        offer.currency,
        offer.base_price_minor,
        (discount.kind, discount.value, discount.currency) if discount else None,
        tuple(sorted(channel.value for channel in offer.channels)),
        document.simorgh_usage_tariff,
    )


def _active_pricing_policy(db: Session, *, product_id: str, now: datetime):
    row = db.execute(
        select(PricingPolicyVersion).where(
            PricingPolicyVersion.product_id == product_id,
            PricingPolicyVersion.status == "enabled",
            PricingPolicyVersion.effective_from <= now,
            (PricingPolicyVersion.effective_until.is_(None))
            | (PricingPolicyVersion.effective_until > now),
        )
    ).scalar_one_or_none()
    if row is None:
        raise catalogue.CommerceRefused(
            "pricing_policy_missing", "no active Owner usage-pricing policy is configured"
        )
    try:
        document = parse_pricing_document(dict(row.config or {}))
    except PricingContractError as error:
        raise catalogue.CommerceRefused(
            "pricing_policy_invalid", "the active usage-pricing policy is invalid"
        ) from error
    if (
        pricing_digest(document) != row.config_digest
        or document.policy_version != row.policy_version
    ):
        raise catalogue.CommerceRefused(
            "pricing_policy_tampered", "the active usage-pricing policy failed integrity checks"
        )
    return document


def publish_package(
    db: Session,
    *,
    config: PackageConfig,
    product_id: str,
    actor_user_id: str,
    reason: str,
    now: datetime | None = None,
) -> PublishedOffering:
    """The Superadmin "add a package" flow, end to end, in one transaction.

    1. Ensure the package key is in the inventory.
    2. Publish the entitlement the config derives (workloads + ceilings).
    3. Publish the commercial version that sells it and grants the entitlement.

    The caller commits. Entitlement is published first so the commercial
    ``validate_draft`` cross-check sees it in force (same session flush).
    """
    now = _as_utc(now or datetime.now(UTC))
    if not actor_user_id or not actor_user_id.strip():
        raise catalogue.CommerceRefused("actor_required", "publishing requires an identified actor")

    ensure_package_in_inventory(
        db,
        product_id=product_id,
        package_key=config.package_key,
        seat_based=False,
        actor_user_id=actor_user_id,
        now=now,
    )

    pricing = _active_pricing_policy(db, product_id=product_id, now=now)
    entitlement = build_entitlement_document(
        config,
        pricing_policy_version=pricing.policy_version,
        compute_unit_micro_eur=pricing.compute_unit_micro_usd,
    )
    version = _next_entitlement_version(db, product_id=product_id, package_key=config.package_key)
    entitlement_id = publish_entitlement_version(
        db,
        document=entitlement,
        product_id=product_id,
        version=version,
        effective_from=now,
        provenance_ref=f"superadmin/{actor_user_id}",
        now=now,
    )

    price_version = f"{config.package_key}-{now:%Y-%m-%d}.v{version}"
    offering = build_commercial_offering(
        config, entitlement_version_id=entitlement_id, price_version=price_version
    )

    # Reject only a duplicate price AND duplicate entitlement. A Code-First
    # capability change is a real package change even at the same EUR price.
    live = catalogue.published(db, product_id=product_id, package_key=config.package_key, now=now)
    if live is not None and _price_signature(live.document) == _price_signature(offering):
        previous_entitlement = db.get(PackageEntitlementVersion, live.entitlement_version_id)
        if previous_entitlement is None:
            raise catalogue.CommerceRefused(
                "entitlement_missing", "the existing package entitlement is unavailable",
                package_key=config.package_key,
            )
        if previous_entitlement.config_digest == document_digest(entitlement):
            raise catalogue.CommerceRefused(
                "price_unchanged",
                "this package already publishes the same price and entitlement",
                package_key=config.package_key,
            )

    return catalogue.publish(
        db,
        offering,
        product_id=product_id,
        actor_user_id=actor_user_id,
        reason=reason,
        now=now,
    )


__all__ = [
    "PRODUCT_ID",
    "ensure_package_in_inventory",
    "publish_package",
]
