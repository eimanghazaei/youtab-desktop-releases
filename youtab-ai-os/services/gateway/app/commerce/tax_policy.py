"""Versioned Owner authority for checkout and invoice VAT."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from app.db.commerce_tax_models import CommerceTaxPolicyVersion
from sqlalchemy import select, text
from sqlalchemy.orm import Session


class TaxPolicyError(ValueError):
    pass


SIMORGH_API_TAX_PRODUCT_ID = "simorgh_api"


def _policy_now(db: Session) -> datetime:
    # PostgreSQL is authoritative for purchase timing; SQLite is a test-only fallback.
    if db.bind.dialect.name == "postgresql":
        return db.execute(text("SELECT clock_timestamp()")).scalar_one()
    return datetime.now(UTC)


def active_policy(
    db: Session, *, product_id: str, now: datetime | None = None
) -> CommerceTaxPolicyVersion:
    now = now or _policy_now(db)
    row = db.execute(
        select(CommerceTaxPolicyVersion).where(
            CommerceTaxPolicyVersion.product_id == product_id,
            CommerceTaxPolicyVersion.status == "enabled",
            CommerceTaxPolicyVersion.effective_from <= now,
            (CommerceTaxPolicyVersion.effective_until.is_(None))
            | (CommerceTaxPolicyVersion.effective_until > now),
        )
    ).scalar_one_or_none()
    if row is None:
        raise TaxPolicyError("no active Owner tax policy is configured")
    return row


def publish_policy(
    db: Session,
    *,
    product_id: str,
    vat_basis_points: int,
    actor_user_id: str,
    reason: str,
    now: datetime | None = None,
) -> CommerceTaxPolicyVersion:
    if not 0 <= vat_basis_points <= 10_000:
        raise TaxPolicyError("VAT basis points must be between 0 and 10000")
    if not actor_user_id.strip() or len(reason.strip()) < 3:
        raise TaxPolicyError("actor and audit reason are required")
    now = now or _policy_now(db)
    current = db.execute(
        select(CommerceTaxPolicyVersion)
        .where(
            CommerceTaxPolicyVersion.product_id == product_id,
            CommerceTaxPolicyVersion.status == "enabled",
            CommerceTaxPolicyVersion.effective_until.is_(None),
        )
        .with_for_update()
    ).scalar_one_or_none()
    if current is not None and current.vat_basis_points == vat_basis_points:
        raise TaxPolicyError("VAT rate is unchanged")
    version = int(current.version) + 1 if current is not None else 1
    if current is not None:
        current.effective_until = now
        current.status = "retired"
        db.flush()
    row = CommerceTaxPolicyVersion(
        id=f"ctpv_{uuid.uuid4().hex}",
        product_id=product_id,
        version=version,
        vat_basis_points=vat_basis_points,
        effective_from=now,
        effective_until=None,
        status="enabled",
        provenance_ref=f"superadmin/{actor_user_id}/{reason.strip()}",
        created_at=now,
    )
    db.add(row)
    db.flush()
    return row


def tax_minor_units(subtotal_minor: int, vat_basis_points: int) -> int:
    if subtotal_minor < 0 or not 0 <= vat_basis_points <= 10_000:
        raise TaxPolicyError("invalid subtotal or VAT rate")
    return (subtotal_minor * vat_basis_points + 5_000) // 10_000


__all__ = ["SIMORGH_API_TAX_PRODUCT_ID", "TaxPolicyError", "active_policy", "publish_policy", "tax_minor_units"]
