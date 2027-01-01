"""Install the approved Free floor for a new ORM-built schema, then verify it."""

from datetime import UTC

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.commerce.canonical import PRODUCT_ID
from app.db.usage_ledger_models import PricingPolicyVersion
from app.entitlements.free_v3 import FREE_V3_DOCUMENT, FREE_V3_ENTITLEMENT_VERSION
from app.entitlements.publication import active_version, publish_entitlement_version
from app.usage.binding import AuthorityRefused, BoundAuthority, authority_for_version, verify_authority


def bootstrap_free_usage(db: Session, *, initial_pricing: dict | None = None) -> BoundAuthority:
    """Caller owns the transaction. Existing installations are read-only here."""
    now = db.scalar(select(func.now()))
    if now.tzinfo is None:  # SQLite CURRENT_TIMESTAMP is naive UTC.
        now = now.replace(tzinfo=UTC)
    if initial_pricing is not None:
        # Migration 0048 owns the pricing identity and document. Installation
        # at head needs 0060's current Free grants, not a fictional paid order.
        db.add(PricingPolicyVersion(**initial_pricing))
        db.flush()
        publish_entitlement_version(
            db, document=FREE_V3_DOCUMENT, product_id=PRODUCT_ID,
            version=FREE_V3_ENTITLEMENT_VERSION, effective_from=now, now=now,
            provenance_ref="owner/free-v3-monthly-ceiling-1eur-2026-08-15",
        )

    active = active_version(
        db, package_key=FREE_V3_DOCUMENT.package_key, product_id=PRODUCT_ID, now=now,
    )
    if active is None:
        raise AuthorityRefused("entitlement_version_missing", "No effective Free entitlement")
    authority = authority_for_version(db, entitlement_version_id=active.id, product_id=PRODUCT_ID)
    return verify_authority(db, authority, product_id=PRODUCT_ID, now=now)
