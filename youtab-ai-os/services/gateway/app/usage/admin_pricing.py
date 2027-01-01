"""Immutable Owner publication service for internal usage-cost policies."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from app.db.usage_ledger_models import PricingPolicyVersion
from sqlalchemy import select
from sqlalchemy.orm import Session

from .pricing import PricingPolicyDocument, pricing_digest


class PricingPublishError(ValueError):
    pass


def publish_policy(
    db: Session,
    *,
    document: PricingPolicyDocument,
    product_id: str,
    actor_user_id: str,
    reason: str,
    now: datetime | None = None,
) -> PricingPolicyVersion:
    """Close the active policy and append its successor in one transaction."""
    if not actor_user_id.strip() or not reason.strip():
        raise PricingPublishError("actor and reason are required")
    now = now or datetime.now(UTC)
    active = db.execute(
        select(PricingPolicyVersion)
        .where(
            PricingPolicyVersion.product_id == product_id,
            PricingPolicyVersion.status == "enabled",
            PricingPolicyVersion.effective_until.is_(None),
        )
        .with_for_update()
    ).scalar_one_or_none()
    if active is not None:
        if active.policy_version == document.policy_version:
            raise PricingPublishError("policy_version must move forward")
        if active.config_digest == pricing_digest(document):
            raise PricingPublishError("an unchanged pricing policy cannot be republished")
        active.effective_until = now
        active.status = "retired"
        db.flush()

    existing = db.execute(
        select(PricingPolicyVersion.id).where(
            PricingPolicyVersion.product_id == product_id,
            PricingPolicyVersion.policy_version == document.policy_version,
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise PricingPublishError("policy_version already exists")

    row = PricingPolicyVersion(
        id=f"ppv_{uuid.uuid4().hex}",
        policy_version=document.policy_version,
        product_id=product_id,
        effective_from=now,
        effective_until=None,
        status="enabled",
        config=document.model_dump(mode="json"),
        config_digest=pricing_digest(document),
        provenance_ref=f"superadmin/{actor_user_id}/{reason.strip()}",
        created_at=now,
    )
    db.add(row)
    db.flush()
    return row


__all__ = ["PricingPublishError", "publish_policy"]
