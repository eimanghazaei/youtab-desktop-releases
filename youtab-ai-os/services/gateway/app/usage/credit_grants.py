"""Owner-grant posting against the existing account credit receipt table."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal

from app.commerce.admin_service import PRODUCT_ID
from app.commerce.catalogue import CommerceRefused, retail_for_entitlement
from app.db.usage_ledger_models import UsageCreditFunding
from app.db.user_models import PLATFORM_TENANT_ID, User
from sqlalchemy import select
from sqlalchemy.orm import Session

from .binding import AuthorityRefused, resolve_authority
from .reservation import _lock_account


class CreditGrantRefused(ValueError):  # noqa: N818 - a denied financial operation
    pass


def post_owner_grant(
    db: Session,
    *,
    billing_account_id: str,
    amount_major: Decimal,
    grant_ref: str,
    actor_user_id: str,
) -> tuple[UsageCreditFunding, bool]:
    """Post once under the reservation lock; caller authenticates Owner + step-up."""
    if not billing_account_id or len(billing_account_id) > 64 or billing_account_id == PLATFORM_TENANT_ID:
        raise CreditGrantRefused("customer account is invalid")
    if not actor_user_id or len(actor_user_id) > 64:
        raise CreditGrantRefused("Owner identity is invalid")
    if not grant_ref or len(grant_ref) > 100 or not grant_ref.isascii() or not all(
        char.isalnum() or char in "-_" for char in grant_ref
    ):
        raise CreditGrantRefused("grant reference is invalid")
    if not amount_major.is_finite() or amount_major <= 0:
        raise CreditGrantRefused("grant amount must be positive and finite")

    _lock_account(db, product_id=PRODUCT_ID, billing_account_id=billing_account_id)
    account = db.scalar(select(User.id).where(
        User.org_id == billing_account_id, User.active.is_(True),
    ).limit(1))
    if account is None:
        raise CreditGrantRefused("active customer account is unavailable")
    source_ref = f"owner:{grant_ref}"
    existing = db.scalar(select(UsageCreditFunding).where(
        UsageCreditFunding.source_ref == source_ref,
    ))
    if existing is not None:
        if (
            existing.billing_account_id != billing_account_id
            or existing.product_id != PRODUCT_ID
            or existing.amount_units != amount_major * existing.units_per_major
            or existing.authorized_by != actor_user_id
            or existing.source_kind != "owner_grant"
        ):
            raise CreditGrantRefused("grant reference conflicts with an existing receipt")
        return existing, True
    try:
        authority = resolve_authority(
            db, billing_account_id=billing_account_id, product_id=PRODUCT_ID,
        )
        offering = retail_for_entitlement(
            db, product_id=PRODUCT_ID,
            entitlement_version_id=authority.entitlement_version_id,
        )
    except (AuthorityRefused, CommerceRefused) as error:
        raise CreditGrantRefused("published customer tariff is unavailable") from error
    tariff = offering.document.simorgh_usage_tariff
    if tariff is None:
        raise CreditGrantRefused("published customer tariff is unavailable")
    exact_units = amount_major * tariff.units_per_major
    if exact_units != exact_units.to_integral_value() or exact_units > 9_223_372_036_854_775_807:
        raise CreditGrantRefused("grant amount exceeds published currency precision")
    amount_units = int(exact_units)
    receipt = UsageCreditFunding(
        id=f"ucf_{uuid.uuid4().hex}", billing_account_id=billing_account_id,
        product_id=PRODUCT_ID, currency=tariff.currency,
        units_per_major=tariff.units_per_major, amount_units=amount_units,
        source_kind="owner_grant", source_ref=source_ref,
        authorized_by=actor_user_id, created_at=datetime.now(UTC),
    )
    db.add(receipt)
    db.flush()
    return receipt, False
