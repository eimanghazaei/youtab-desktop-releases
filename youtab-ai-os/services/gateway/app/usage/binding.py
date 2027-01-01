"""Bound authority: resolve it once at reserve time, verify it forever after.

The rule this module exists to make structural
----------------------------------------------
Settlement must be explained by the entitlement and the prices that were in
force when the work was reserved — never by whatever is in force now, and never
by a document the caller happened to hand in. Two different mistakes lead to
the same place:

* **Re-resolving at settlement.** An entitlement published between reserve and
  settle would silently re-rate work already done, in either direction: a
  tightened limit turns completed work into an overage nobody incurred, and a
  loosened one absorbs an overage that really happened.
* **Trusting a passed-in document.** ``settle(..., pricing=cheap_rates)`` is not
  a hypothetical: a version *string* can be checked against the reservation,
  but the rates inside the object cannot be, so a caller with the right version
  string could still supply any numbers it liked. The only fix is to stop
  accepting the object at all.

So the lifecycle takes no documents. It takes row identifiers, and this module
loads the exact rows those identifiers name and re-derives the documents from
them. Every load re-checks four things, in this order, because each one is a
different failure and they must not be reported as each other:

    missing      the row named by the reservation is gone
    conflicting  the row exists but describes a different package or product,
                 or the entitlement and the pricing policy disagree about which
                 policy the entitlement was priced under
    malformed    the stored JSON no longer parses into a valid document
    tampered     it parses, but no longer recomputes to its published digest

The digest check is the one that turns "immutable" from a promise into a
property. A published version is bytes plus a SHA-256 of those bytes; a row
edited in place — by a console, a botched migration, a helpful fix — still
parses and still looks reasonable, and stops matching. That is the only signal
available after the fact, so it is checked on every read rather than on a
schedule.

Reserve time versus settle time
-------------------------------
They differ in exactly one respect, deliberately. At reserve time a version
must be **in force**: enabled, started, not yet ended. At settlement it must
merely still **exist** and still verify — a version that was superseded while
the request was in flight is the correct one to settle under, and requiring it
to be current would refuse work that was legitimately authorised.

Pricing is selected by name, never by recency
---------------------------------------------
There is no "current pricing policy for this product" lookup anywhere. The
entitlement document names the policy version its cost arithmetic assumes, and
that name is what gets resolved. Two policies may therefore be in force for one
product at the same time without any ambiguity, because nothing ever asks which
one is newer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from app.db.entitlement_models import PackageEntitlementVersion
from app.db.usage_ledger_models import PricingPolicyVersion, UsageReservation
from app.entitlements.contracts import (
    EntitlementContractError,
    EntitlementDocument,
    document_digest,
    parse_document,
)
from app.entitlements.resolver import (
    UsageGovernanceUnavailable,
    resolve_effective_package,
)
from sqlalchemy.orm import Session

from .contracts import UsageRefusalCode, UsageRefused
from .pricing import (
    PricingContractError,
    PricingPolicyDocument,
    parse_pricing_document,
    pricing_digest,
)

log = logging.getLogger(__name__)


class AuthorityRefused(UsageRefused):
    """Bound authority is missing, conflicting, malformed or tampered.

    Public code is always ``governance_unavailable`` — a user cannot fix a
    tampered policy row and must not be told which of the four it was, because
    the distinction is a map of the system's internals. ``operational_code``
    carries the precise reason for operators and for later Admin surfaces.
    """

    def __init__(self, operational_code: str, detail: str, **context: object) -> None:
        super().__init__(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE,
            detail,
            operational_code=operational_code,
            **context,
        )
        self.operational_code = operational_code


@dataclass(frozen=True)
class BoundAuthority:
    """The exact, verified pair of published rows one operation is bound to.

    Frozen, and carrying the row ids rather than only the documents, because
    what gets written onto the reservation must be the identity of the row that
    was verified — not a document that merely looked like it.
    """

    product_id: str
    package_key: str
    entitlement_version_id: str
    entitlement_version: int
    entitlements: EntitlementDocument
    pricing_policy_id: str
    pricing_policy_version: str
    pricing: PricingPolicyDocument


def _as_utc(value: datetime) -> datetime:
    """Compare timestamps in UTC whatever the driver returned.

    SQLite hands back naive datetimes for timezone-aware columns; comparing one
    against an aware ``now`` raises, and an in-force check that raises refuses a
    request instead of selecting a version.
    """
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _entitlement_row(db: Session, version_id: str) -> PackageEntitlementVersion:
    row = db.get(PackageEntitlementVersion, version_id)
    if row is None:
        # The reservation carries a foreign key, so reaching this means the
        # constraint was dropped or the row was removed out of band. Either way
        # the operation can no longer be explained, and an unexplainable
        # settlement must not be written.
        raise AuthorityRefused(
            "entitlement_version_missing",
            "the entitlement version bound to this operation no longer exists",
        )
    return row


def _pricing_row(db: Session, policy_id: str, policy_version: str) -> PricingPolicyVersion:
    row = db.get(PricingPolicyVersion, policy_id)
    if row is None:
        raise AuthorityRefused(
            "pricing_policy_missing",
            "the pricing policy bound to this operation no longer exists",
        )
    if row.policy_version != policy_version:
        # The composite foreign key makes this unreachable through the ORM.
        # It is checked anyway because a constraint is one control on one
        # engine, and the failure it guards against — evidence claiming rates
        # it was not priced under — is not recoverable after the fact.
        raise AuthorityRefused(
            "pricing_policy_conflict",
            "the bound pricing policy id and version name different rows",
        )
    return row


def _verified_entitlement(row: PackageEntitlementVersion) -> EntitlementDocument:
    try:
        document = parse_document(dict(row.config or {}))
    except EntitlementContractError as error:
        log.error(
            "usage outcome=entitlement_document_invalid package=%s version=%s",
            row.package_key,
            row.version,
        )
        raise AuthorityRefused(
            "entitlement_document_invalid",
            "the bound entitlement document is not valid",
        ) from error

    if document_digest(document) != row.config_digest:
        log.error(
            "usage outcome=entitlement_document_tampered package=%s version=%s",
            row.package_key,
            row.version,
        )
        raise AuthorityRefused(
            "entitlement_document_tampered",
            "the bound entitlement document no longer matches its published digest",
        )
    # The row's key and the document's key are two independent statements about
    # the same fact. A row relabelled from 'free' to 'pro' keeps its digest —
    # the key inside the document is what the digest covers — so only comparing
    # them catches it.
    if document.package_key != row.package_key:
        raise AuthorityRefused(
            "entitlement_document_conflict",
            "the bound entitlement row and document name different packages",
        )
    return document


def _verified_pricing(row: PricingPolicyVersion) -> PricingPolicyDocument:
    try:
        document = parse_pricing_document(dict(row.config or {}))
    except PricingContractError as error:
        log.error("usage outcome=pricing_document_invalid policy=%s", row.policy_version)
        raise AuthorityRefused(
            "pricing_document_invalid",
            "the bound pricing policy document is not valid",
        ) from error

    if pricing_digest(document) != row.config_digest:
        log.error("usage outcome=pricing_document_tampered policy=%s", row.policy_version)
        raise AuthorityRefused(
            "pricing_document_tampered",
            "the bound pricing policy no longer matches its published digest",
        )
    if document.policy_version != row.policy_version:
        raise AuthorityRefused(
            "pricing_document_conflict",
            "the bound pricing row and document name different policy versions",
        )
    return document


def _declared_policy_version(document: EntitlementDocument, row: PackageEntitlementVersion) -> str:
    """Which pricing policy this entitlement version was published against.

    Two places record it: the row column (present since 0047, so every version
    has one) and the document field (schema 1.1 only). Where both exist they
    must agree — a disagreement means one of them was edited, and picking
    either would price an account under rates nobody approved for it.
    """
    from_row = row.pricing_policy_version
    from_document = document.pricing_policy_version
    if from_document is not None and from_document != from_row:
        raise AuthorityRefused(
            "entitlement_pricing_conflict",
            "the bound entitlement row and document name different pricing policies",
        )
    if not from_row:
        raise AuthorityRefused(
            "entitlement_pricing_missing",
            "the bound entitlement version names no pricing policy",
        )
    return from_row


def _bind(
    db: Session,
    *,
    entitlement_row: PackageEntitlementVersion,
    product_id: str,
    pricing_policy_id: str | None,
    pricing_policy_version: str | None,
    now: datetime | None = None,
) -> BoundAuthority:
    """Verify one entitlement row and the pricing policy it names, together.

    ``pricing_policy_id``/``pricing_policy_version`` are supplied only on the
    settlement path, where the reservation already recorded which row was
    bound. At reserve time they are ``None`` and the policy is looked up by the
    name the entitlement declares.

    ``now`` is supplied only when NEW work is being authorised, and switches on
    the in-force requirement for both rows. Settlement passes ``None``: a
    version superseded while a request was in flight is the correct one to
    settle under, and requiring it to still be current would refuse work that
    was legitimately authorised.
    """
    if entitlement_row.product_id != product_id:
        raise AuthorityRefused(
            "entitlement_product_conflict",
            "the bound entitlement version belongs to a different product",
        )
    document = _verified_entitlement(entitlement_row)
    declared = _declared_policy_version(document, entitlement_row)

    if pricing_policy_id is None:
        rows = (
            db.query(PricingPolicyVersion)
            .filter(
                PricingPolicyVersion.product_id == product_id,
                PricingPolicyVersion.policy_version == declared,
            )
            .all()
        )
        if not rows:
            raise AuthorityRefused(
                "pricing_policy_missing",
                "the pricing policy this entitlement names is not published",
            )
        if len(rows) > 1:
            # A unique constraint covers (product_id, policy_version). Failing
            # closed here as well, for the same reason the entitlement resolver
            # does: a constraint that exists on one engine is not a control,
            # and ``.first()`` would price an account by whichever row the
            # planner returned.
            log.error("usage outcome=multiple_pricing_rows policy=%s", declared)
            raise AuthorityRefused(
                "pricing_policy_conflict",
                "more than one published pricing policy carries this version",
            )
        pricing_row = rows[0]
    else:
        if pricing_policy_version is None or pricing_policy_version != declared:
            raise AuthorityRefused(
                "entitlement_pricing_conflict",
                "the bound pricing policy is not the one this entitlement was published against",
            )
        pricing_row = _pricing_row(db, pricing_policy_id, pricing_policy_version)
        if pricing_row.product_id != product_id:
            raise AuthorityRefused(
                "pricing_product_conflict",
                "the bound pricing policy belongs to a different product",
            )

    pricing = _verified_pricing(pricing_row)
    if now is not None:
        _require_in_force(
            status=entitlement_row.status,
            effective_from=entitlement_row.effective_from,
            effective_until=entitlement_row.effective_until,
            now=now,
            operational_code="entitlement_version_not_in_force",
            detail="the entitlement version is not in force",
        )
        _require_in_force(
            status=pricing_row.status,
            effective_from=pricing_row.effective_from,
            effective_until=pricing_row.effective_until,
            now=now,
            operational_code="pricing_policy_not_in_force",
            detail="the pricing policy this entitlement names is not in force",
        )
    return BoundAuthority(
        product_id=product_id,
        package_key=entitlement_row.package_key,
        entitlement_version_id=entitlement_row.id,
        entitlement_version=int(entitlement_row.version),
        entitlements=document,
        pricing_policy_id=pricing_row.id,
        pricing_policy_version=pricing_row.policy_version,
        pricing=pricing,
    )


def _require_in_force(
    *,
    status: str,
    effective_from: datetime,
    effective_until: datetime | None,
    now: datetime,
    operational_code: str,
    detail: str,
) -> None:
    """Reserve-time only. Settlement deliberately does not call this."""
    if status != "enabled":
        raise AuthorityRefused(operational_code, detail)
    if _as_utc(effective_from) > now:
        raise AuthorityRefused(operational_code, detail)
    if effective_until is not None and _as_utc(effective_until) <= now:
        raise AuthorityRefused(operational_code, detail)


def resolve_authority(
    db: Session,
    *,
    billing_account_id: str,
    product_id: str,
    now: datetime | None = None,
) -> BoundAuthority:
    """The authority a NEW operation binds. Server-derived, start to finish.

    ``billing_account_id`` comes from the authenticated principal's database
    row. Nothing here reads a package, a plan, a price or a paid flag from a
    request: the effective package is resolved by
    :func:`app.entitlements.resolver.resolve_effective_package`, which resolves
    every unverified, pending, failed, cancelled or missing payment state to
    Free rather than to whatever the client claimed.
    """
    now = now or datetime.now(UTC)
    try:
        package = resolve_effective_package(
            db, billing_account_id=billing_account_id, product_id=product_id, now=now
        )
    except UsageGovernanceUnavailable as error:
        # One refusal type on the usage path. The operator-facing code is
        # preserved so the reason is not flattened into "something went wrong".
        raise AuthorityRefused(error.operational_code, str(error)) from error

    return _bind(
        db,
        entitlement_row=_entitlement_row(db, package.entitlement_version_id),
        product_id=product_id,
        pricing_policy_id=None,
        pricing_policy_version=None,
        now=now,
    )


def authority_for_version(
    db: Session, *, entitlement_version_id: str, product_id: str
) -> BoundAuthority:
    """What ONE published entitlement version allows, and at what rates.

    The read-only form, used where a version is named rather than resolved: an
    Admin surface asking what a draft would grant, a commercial package version
    being validated against the entitlement it links to. Verifies exactly what
    the lifecycle verifies — a caller cannot learn what a tampered version says,
    because a tampered version is refused here too.
    """
    return _bind(
        db,
        entitlement_row=_entitlement_row(db, entitlement_version_id),
        product_id=product_id,
        pricing_policy_id=None,
        pricing_policy_version=None,
    )


def verify_authority(
    db: Session,
    authority: BoundAuthority,
    *,
    product_id: str,
    now: datetime | None = None,
) -> BoundAuthority:
    """Re-derive a supplied authority from the database, or refuse it.

    The lifecycle accepts a pre-resolved authority so a caller that has already
    resolved one (and a test that publishes its own package) need not resolve it
    twice. That would be a hole if the object were trusted, so it is not: only
    its row identifiers are read, the rows are loaded and verified exactly as
    they would be on the settlement path, and the RETURNED authority is the one
    re-derived here. A hand-built object with generous limits therefore changes
    nothing — the limits that get enforced are the published ones.

    ``product_id`` is THE OPERATION'S product, not the authority's, and the two
    are required to agree. Verifying against the object's own product while the
    reservation is written with the caller's would let a reservation be created
    that no settlement can ever load — fail-closed, but only at settlement,
    after a slot and an allowance were already spent.

    This is a reserve-time path, so ``now`` applies the in-force requirement:
    supplying an authority is not a way to bind a retired or not-yet-effective
    version that :func:`resolve_authority` would have refused.
    """
    if authority.product_id != product_id:
        raise AuthorityRefused(
            "authority_product_conflict",
            "the supplied authority belongs to a different product than this operation",
        )
    row = _entitlement_row(db, authority.entitlement_version_id)
    rebuilt = _bind(
        db,
        entitlement_row=row,
        product_id=product_id,
        pricing_policy_id=authority.pricing_policy_id,
        pricing_policy_version=authority.pricing_policy_version,
        now=now or datetime.now(UTC),
    )
    if rebuilt.package_key != authority.package_key:
        raise AuthorityRefused(
            "entitlement_package_conflict",
            "the supplied authority names a different package than the version it cites",
        )
    return rebuilt


def authority_for_reservation(db: Session, reservation: UsageReservation) -> BoundAuthority:
    """The authority ONE EXISTING reservation is bound to. Never re-resolved.

    Reads only what the reservation recorded at reserve time — which the
    database trigger ``trg_usage_reservation_authority_immutable`` makes
    unchangeable after INSERT — and refuses if those rows have since gone
    missing, been relabelled, stopped parsing or stopped matching their
    digests. There is deliberately no call to
    :func:`resolve_effective_package` on this path: what the account is
    entitled to *now* has no bearing on what it was entitled to when the work
    ran.
    """
    row = _entitlement_row(db, reservation.entitlement_version_id)
    if row.package_key != reservation.package_key:
        raise AuthorityRefused(
            "entitlement_package_conflict",
            "the bound entitlement version no longer names the package this operation used",
        )
    return _bind(
        db,
        entitlement_row=row,
        product_id=reservation.product_id,
        pricing_policy_id=reservation.pricing_policy_id,
        pricing_policy_version=reservation.pricing_policy_version,
    )


__all__ = [
    "AuthorityRefused",
    "BoundAuthority",
    "authority_for_reservation",
    "authority_for_version",
    "resolve_authority",
    "verify_authority",
]
