"""The authoritative package resolver — one answer to "what may this account do".

The central law
---------------
An account without an active, purchased and server-verified paid package is
**Free**. Not refused, not unlimited — Free. Every one of these resolves the
same way::

    no subscription          inactive           cancelled
    expired                  pending payment    incomplete payment
    failed payment           unverified payment trial without entitlement
    malformed row            stale row

That list is the whole point of this module. The behaviour it replaces raised
``403 no_active_subscription`` for the first entry, which made "has not paid"
indistinguishable from "is not allowed to use the product" — and the obvious
patch for that (treat a missing row as unrestricted) is worse, because it turns
the most common state in the system into unlimited access.

Where a package may come from
-----------------------------
Exactly two places, and neither is the request::

    authenticated principal (JWT -> DB user row)
      -> billing account = the user's org, read server-side
      -> verified active paid subscription, if one exists
      -> that package's versioned entitlement document
      -> otherwise the canonical Free document

Nothing here reads an ``org_id``, ``account_id``, ``package`` or ``plan`` from a
request body, a query parameter, a header or a JWT claim. The billing account
comes from the authenticated user's database row; a caller who puts
``{"org_id": "someone-elses-org"}`` in a Chat payload changes nothing, because
this function is never given the payload.

Failing closed
--------------
Three states are refusals rather than fallbacks, and they refuse *upward* to
503 rather than downward to Free:

* a paid subscription with no valid versioned entitlement — the account has
  paid for something this deployment cannot describe;
* two conflicting active paid subscriptions — picking either one is picking
  nondeterministically what somebody is charged for;
* a missing or unparsable Free document — the floor itself is gone.

Silently serving Free in the first two would under-deliver a paid account;
silently serving anything in the third would be enforcement theatre. All three
must reach an operator, so all three raise.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

from app.db.entitlement_models import PackageEntitlementVersion
from app.db.subscription_models import Subscription
from sqlalchemy.orm import Session

from .contracts import (
    EntitlementContractError,
    EntitlementDocument,
    document_digest,
    parse_document,
)
from .free_v1 import FREE_PACKAGE_KEY

log = logging.getLogger(__name__)


class UsageGovernanceUnavailable(RuntimeError):  # noqa: N818 - reads as its RFC 7807 slug
    """Entitlement state is missing or inconsistent. Never carries account data.

    Maps to ``youtab/usage-governance-unavailable`` (503). The message is for
    operators; it names a package and a reason, never a user, an amount or a
    provider.
    """

    def __init__(self, reason: str, *, operational_code: str) -> None:
        super().__init__(reason)
        self.operational_code = operational_code


#: Subscription rows in any of these states grant nothing. Listed positively —
#: the check below requires "active", it does not enumerate the ways to be
#: inactive — so a status this code has never heard of is Free, not a bypass.
_ACTIVE_SUBSCRIPTION_STATUS: Final[str] = "active"


@dataclass(frozen=True)
class EffectivePackage:
    """What one authenticated account may do right now.

    ``source`` is here so an operator reading an audit line can tell a Free
    account from an account whose paid entitlement failed to resolve into
    something that merely looks like Free. Those must never look alike.
    """

    package_key: str
    public_name: str
    version: int
    product_id: str
    entitlements: EntitlementDocument
    pricing_policy_version: str
    source: str  # "canonical_free" | "verified_subscription"
    #: The exact published row this answer came from. Carried so a reservation
    #: can bind the ROW rather than a version number: a number is a label that
    #: a later publication could reuse, an id names one immutable document for
    #: as long as it exists.
    entitlement_version_id: str = ""
    subscription_id: str | None = None

    @property
    def is_free(self) -> bool:
        return self.package_key == FREE_PACKAGE_KEY


def _load_active_version(
    db: Session, *, product_id: str, package_key: str, now: datetime
) -> PackageEntitlementVersion:
    """The one enabled, in-force entitlement version for a package.

    Duplicates fail closed here as well as in the schema. A unique partial index
    is the right control, but it is one control on one engine; a resolver that
    took ``.first()`` would spend an account's allowance against whichever row
    the planner happened to return.
    """
    rows = (
        db.query(PackageEntitlementVersion)
        .filter(
            PackageEntitlementVersion.product_id == product_id,
            PackageEntitlementVersion.package_key == package_key,
            PackageEntitlementVersion.status == "enabled",
        )
        .all()
    )
    # Both bounds are compared in Python, through _as_utc. Pushing them into SQL
    # looks tidier and is wrong on SQLite, which hands back naive datetimes for
    # timezone-aware columns: the comparison then raises, and an entitlement
    # lookup that raises fails a request instead of selecting a version.
    in_force = [
        r
        for r in rows
        if _as_utc(r.effective_from) <= now
        and (r.effective_until is None or _as_utc(r.effective_until) > now)
    ]

    if not in_force:
        raise UsageGovernanceUnavailable(
            f"no active entitlement version for package {package_key!r}",
            operational_code="entitlement_version_missing",
        )
    if len(in_force) > 1:
        # Ambiguity about what somebody is allowed is not resolvable by picking.
        log.error(
            "entitlement outcome=multiple_active_versions package=%s product=%s count=%d",
            package_key,
            product_id,
            len(in_force),
        )
        raise UsageGovernanceUnavailable(
            f"multiple active entitlement versions for package {package_key!r}",
            operational_code="entitlement_version_conflict",
        )
    return in_force[0]


def _document_of(row: PackageEntitlementVersion) -> EntitlementDocument:
    """Parse and integrity-check one stored version.

    The digest comparison is the immutability control doing work: a row edited
    in place — by a console, a migration mistake, or a well-meaning fix — no
    longer matches the digest published with it, and is refused rather than
    enforced.
    """
    try:
        document = parse_document(dict(row.config or {}))
    except EntitlementContractError as error:
        log.error(
            "entitlement outcome=document_invalid package=%s version=%s",
            row.package_key,
            row.version,
        )
        raise UsageGovernanceUnavailable(
            f"entitlement document for {row.package_key!r} v{row.version} is not valid",
            operational_code="entitlement_document_invalid",
        ) from error

    if document_digest(document) != row.config_digest:
        log.error(
            "entitlement outcome=document_digest_mismatch package=%s version=%s",
            row.package_key,
            row.version,
        )
        raise UsageGovernanceUnavailable(
            f"entitlement document for {row.package_key!r} v{row.version} was modified in place",
            operational_code="entitlement_document_tampered",
        )
    return document


def _verified_paid_subscriptions(
    db: Session, *, billing_account_id: str, product_id: str, now: datetime
) -> list[Subscription]:
    """Subscriptions that actually grant a paid package.

    Every clause is a way the previous behaviour would have granted paid access
    it should not have. ``status == "active"`` alone is not payment: a row can
    be created optimistically at checkout and sit there after the card is
    declined. ``payment_verified_at`` is set only by a server-side billing
    event, so an unverified, pending, incomplete or failed payment resolves to
    Free rather than to the package somebody started buying.
    """
    candidates = (
        db.query(Subscription)
        .filter(
            Subscription.org_id == billing_account_id,
            Subscription.product_id == product_id,
            Subscription.active.is_(True),
            Subscription.status == _ACTIVE_SUBSCRIPTION_STATUS,
        )
        .all()
    )

    verified: list[Subscription] = []
    for row in candidates:
        package_key = getattr(row, "package_key", None)
        # A subscription that names no package cannot grant one. This is the
        # migration-safe path: every pre-existing row has a NULL package_key and
        # therefore grants Free until it is deliberately mapped to a package.
        if not package_key or package_key == FREE_PACKAGE_KEY:
            continue
        if getattr(row, "payment_verified_at", None) is None:
            continue
        period_end = getattr(row, "current_period_end", None)
        if period_end is not None and _as_utc(period_end) <= now:
            continue  # expired
        verified.append(row)
    return verified


def _as_utc(value: datetime) -> datetime:
    """Compare timestamps in UTC, whatever the driver handed back.

    SQLite returns naive datetimes for timezone-aware columns. Comparing a naive
    value against an aware ``now`` raises, and an expiry check that raises is an
    expiry check that fails a request instead of expiring a subscription.
    """
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def resolve_effective_package(
    db: Session,
    *,
    billing_account_id: str,
    product_id: str,
    now: datetime | None = None,
) -> EffectivePackage:
    """Resolve what this billing account may do. Server-authoritative.

    ``billing_account_id`` must come from the authenticated user's database row
    (``get_current_user()["tenant_id"]``), never from a request. ``now`` is
    injectable so rolling-window behaviour is testable against a controlled
    clock rather than by sleeping.
    """
    now = now or datetime.now(UTC)

    verified = _verified_paid_subscriptions(
        db, billing_account_id=billing_account_id, product_id=product_id, now=now
    )

    if len(verified) > 1:
        # Two active paid subscriptions for one account and product. Charging
        # against either is charging arbitrarily, so nothing proceeds.
        log.error(
            "entitlement outcome=conflicting_active_subscriptions product=%s count=%d",
            product_id,
            len(verified),
        )
        raise UsageGovernanceUnavailable(
            "conflicting active paid subscriptions for one account and product",
            operational_code="subscription_conflict",
        )

    if verified:
        subscription = verified[0]
        package_key = subscription.package_key
        # A paid account whose package has no published entitlement fails
        # closed. Falling back to Free here would quietly downgrade somebody who
        # paid, and it is exactly the state a half-finished package rollout
        # produces — so it must be loud.
        row = _load_active_version(db, product_id=product_id, package_key=package_key, now=now)
        document = _document_of(row)
        return EffectivePackage(
            package_key=package_key,
            public_name=document.public_name,
            version=row.version,
            product_id=product_id,
            entitlements=document,
            pricing_policy_version=row.pricing_policy_version,
            source="verified_subscription",
            entitlement_version_id=row.id,
            subscription_id=subscription.id,
        )

    # Canonical Free. No row per account, by design: this is the floor every
    # account stands on, including one created a second ago.
    row = _load_active_version(db, product_id=product_id, package_key=FREE_PACKAGE_KEY, now=now)
    document = _document_of(row)
    return EffectivePackage(
        package_key=FREE_PACKAGE_KEY,
        public_name=document.public_name,
        version=row.version,
        product_id=product_id,
        entitlements=document,
        pricing_policy_version=row.pricing_policy_version,
        source="canonical_free",
        entitlement_version_id=row.id,
        subscription_id=None,
    )


__all__ = [
    "EffectivePackage",
    "UsageGovernanceUnavailable",
    "resolve_effective_package",
]
