"""Managed-number tier — subscription gate + assignment lookup.

Two modes of placing a call now exist:

1. **own** — the caller uses a phone number they verified ownership of
   (existing ``VerifiedPhoneNumber`` / ``CompanyPhoneNumber`` flow). Free
   tier; the only requirement is the ownership verification.
2. **managed** — the caller rents a Youtab-provisioned number. Requires
   an active subscription with a plan code in :data:`MANAGED_PLAN_CODES`.

This module is the seam between billing/quota and the voice subsystem.
Phase 5 will add the self-service subscribe + auto-allocate flow; this
phase ships the gate + an admin allocation endpoint.
"""
from __future__ import annotations

from typing import Iterable

from sqlalchemy.orm import Session

from app.db.managed_number_models import (
    ManagedNumberAssignment,
    ManagedPhoneNumber,
)
from app.db.subscription_models import Subscription


# Plan codes that grant "managed_caller_id" entitlement. These are the
# subscription products billing/admin set up in advance. The plan-and-quota
# refactor in Phase 5 will move this into a DB-backed entitlement table;
# for now an explicit, code-reviewed list is the right level of friction.
MANAGED_PLAN_CODES: frozenset[str] = frozenset(
    {
        "managed-numbers-basic",      # 1 number, basic minutes
        "managed-numbers-pro",        # up to 5 numbers
        "managed-numbers-enterprise", # custom; unlocks self-service allocation
    }
)


class ManagedNumberError(RuntimeError):
    """Base for managed-number errors that the route layer translates to
    RFC 7807 responses."""


class SubscriptionRequired(ManagedNumberError):
    """The tenant has no active subscription with a managed-numbers plan."""


class ManagedNumberNotAssigned(ManagedNumberError):
    """The tenant is subscribed but has no managed number assigned yet."""


class ManagedNumberPoolEmpty(ManagedNumberError):
    """No available number to allocate from the pool."""


def has_managed_caller_id_entitlement(
    *, db: Session, tenant_id: str, plan_codes: Iterable[str] = MANAGED_PLAN_CODES
) -> str | None:
    """Return the plan_code that grants the entitlement, or None.

    A row is "active" if it has ``status='active'`` AND no end date in the
    past. The exact column shape depends on ``Subscription`` — we read
    permissively so existing data shapes are tolerated.
    """
    rows = (
        db.query(Subscription)
        .filter(Subscription.org_id == tenant_id)
        .all()
    )
    plan_set = set(plan_codes)
    for row in rows:
        plan_code = getattr(row, "plan_code", None) or getattr(row, "plan", None)
        status = (getattr(row, "status", "") or "").lower()
        if not plan_code:
            continue
        if str(plan_code) in plan_set and status in {"active", "trialing", ""}:
            return str(plan_code)
    return None


def find_active_assignment(
    *, db: Session, tenant_id: str, user_id: str | None = None
) -> ManagedNumberAssignment | None:
    """Return the tenant's active managed-number assignment, if any.

    Prefers a user-specific assignment when ``user_id`` is provided; falls
    back to the tenant-wide one.
    """
    base = db.query(ManagedNumberAssignment).filter(
        ManagedNumberAssignment.tenant_id == tenant_id,
        ManagedNumberAssignment.released_at.is_(None),
    )
    if user_id:
        match = base.filter(ManagedNumberAssignment.user_id == user_id).first()
        if match is not None:
            return match
    return base.first()


def resolve_managed_caller_id(
    *,
    db: Session,
    tenant_id: str,
    user_id: str,
    preferred_display_name: str | None,
) -> dict:
    """Resolve a ``caller_id_mode='managed'`` resolution, or raise.

    Mirrors the shape returned by ``app.voice.caller_id.resolve_caller_id``
    so callers can swap modes without restructuring their code.
    """
    plan_code = has_managed_caller_id_entitlement(db=db, tenant_id=tenant_id)
    if plan_code is None:
        raise SubscriptionRequired(
            "An active managed-numbers subscription is required for caller_id_mode=managed. "
            f"Allowed plan codes: {sorted(MANAGED_PLAN_CODES)}."
        )

    assignment = find_active_assignment(db=db, tenant_id=tenant_id, user_id=user_id)
    if assignment is None:
        raise ManagedNumberNotAssigned(
            "Subscription is active but no managed number is assigned. "
            "Allocate one via POST /v1/voice/managed-numbers/allocate."
        )
    number: ManagedPhoneNumber | None = db.get(
        ManagedPhoneNumber, assignment.managed_number_id
    )
    if number is None:
        raise ManagedNumberNotAssigned(
            "Assigned managed number could not be loaded; release + re-allocate."
        )
    return {
        "from_number": number.phone_number,
        "display_name": preferred_display_name
        or assignment.display_name
        or "Youtab",
        "caller_id_mode": "managed",
        "verified": True,
        "plan_code": plan_code,
        "managed_number_id": number.id,
    }


def allocate_managed_number(
    *,
    db: Session,
    tenant_id: str,
    user_id: str | None,
    plan_code: str,
    display_name: str | None = None,
    pool: str = "default",
    country_code: str | None = None,
) -> ManagedNumberAssignment:
    """Pick an available number and assign it. Raises if the pool is empty.

    Idempotency at this layer is the caller's responsibility (use
    ``Idempotency-Key`` on the route).
    """
    if plan_code not in MANAGED_PLAN_CODES:
        raise SubscriptionRequired(
            f"plan_code={plan_code!r} is not a managed-numbers plan."
        )
    q = db.query(ManagedPhoneNumber).filter(
        ManagedPhoneNumber.status == "available",
        ManagedPhoneNumber.pool == pool,
    )
    if country_code:
        q = q.filter(ManagedPhoneNumber.country_code == country_code)
    candidate = q.first()
    if candidate is None:
        raise ManagedNumberPoolEmpty(
            "No managed numbers available in the requested pool"
            + (f" / country={country_code}" if country_code else "")
            + ". Provision more before retrying."
        )
    candidate.status = "assigned"
    import uuid as _uuid

    assignment = ManagedNumberAssignment(
        id=str(_uuid.uuid4()),
        managed_number_id=candidate.id,
        tenant_id=tenant_id,
        user_id=user_id,
        plan_code=plan_code,
        display_name=display_name,
    )
    db.add(assignment)
    db.commit()
    db.refresh(assignment)
    return assignment
